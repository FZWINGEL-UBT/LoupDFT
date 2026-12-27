"""Molecular TenXC presets, including the closed-shell ``TenXCV7.v10`` model.

The original v7 equations below do not describe the v10 signed exchange
window, common Coulomb fit or ring correlation. See ``docs/tenxc.md`` for v10.

Original v7 physics:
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

import concurrent.futures
import contextlib
import ctypes
import os
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._lib import lib as _raw_lib
from .gto import DensityFit, ThcFit, _opt_ptr, _ptr
from .tenxc import _environment_energy_vmat, imaginary_freq_quadrature, num_core_orbitals, prune_auxmol_lr

_GIB = 1 << 30
# Locked sigma^2 value matched by the v7-diff UEG complement in src/operators/xc_sr_v7.hpp (Shee et al., JPCL 12, 12084 (2021)).
V7_DIFF_SIGMA2 = 4.0
_V72_MR_MODE_LEGACY = 0
_V72_MR_MODE_RING_DIFF = 3
_V72_MR_MODE_LOG_RPA = 4
_SOSEX_MODE_MAP = {
    "none": 0,
    "off": 0,
    "false": 0,
    "0": 0,
    "vh_res_w2": 1,
    "on": 1,
    "true": 1,
    "1": 1,
}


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
        "ldft_gto_v7_last_stats": (
            [vp, dp, ci, ip, ci, ctypes.POINTER(ctypes.c_ulonglong), ci],
            ci,
        ),
        "ldft_gto_set_v72_xc": ([vp, cd, cd, ci], ci),
        "ldft_gto_set_v8_xc": ([vp, cd, cd, ci, cd], ci),
        "ldft_gto_v72_corr": (
            [vp, dp, ci, ci, dp, ci, dp, dp, dp, ci, cd, cd, cd, dp, dp, ci, ci, ci, cd, ci, dp, dp],
            ci,
        ),
        "ldft_gto_v72_corr_uks": (
            [vp, dp, ci, ci, dp, ci, dp, dp, dp, ci, ci, dp, ci, dp, dp, dp, ci, cd, cd, cd, dp, dp, ci, ci, ci, cd, ci, dp, dp],
            ci,
        ),
        "ldft_gto_v8_corr_uks": (
            [vp, dp, ci, ci, dp, ci, dp, dp, dp, ci, ci, dp, ci, dp, dp, dp, ci, cd, cd, cd, dp, dp, ci, ci, ci, cd, ci, dp, ci, dp, dp],
            ci,
        ),
        "ldft_gto_thc_v72_corr": (
            [vp, vp, dp, ci, ci, dp, ci, dp, dp, dp, ci, cd, cd, cd, dp, dp, ci, ci, ci, cd, ci, dp, dp],
            ci,
        ),
        "ldft_gto_thc_v72_corr_uks": (
            [vp, vp, dp, ci, ci, dp, ci, dp, dp, dp, ci, ci, dp, ci, dp, dp, dp, ci, cd, cd, cd, dp, dp, ci, ci, ci, cd, ci, dp, dp],
            ci,
        ),
        "ldft_gto_thc_v8_corr_uks": (
            [vp, vp, dp, ci, ci, dp, ci, dp, dp, dp, ci, ci, dp, ci, dp, dp, dp, ci, cd, cd, cd, dp, dp, ci, ci, ci, cd, ci, dp, ci, dp, dp],
            ci,
        ),
        "ldft_gto_v72_nmr_response": (
            [
                vp, dp, ci, ci, dp, ci, dp, dp, dp, dp, dp, dp, dp, ci, dp, dp, ci,
                cd, cd, cd, cd, ci, cd, ci, ci, ci, ci, ci, ci,
                dp, dp, dp, dp, dp, dp, dp, dp, dp, dp,
            ],
            ci,
        ),
        "ldft_gto_v7_nmr_response_ex": (
            [
                vp, dp, ci, ci, dp, ci, dp, dp, dp, dp, dp, dp, dp, ci, dp, dp, ci,
                cd, cd, cd, cd, ci, cd, ci, ci, ci, ci, ci,
                dp, dp, dp, dp, dp, dp, dp, dp, dp, dp,
            ],
            ci,
        ),
        "ldft_gto_v7_pgg_grad_rks": (
            [
                vp, dp, ci, dp, ci, ip, dp, ci, dp, ip, ip, dp, cd, ci, cd, dp, dp, dp,
            ],
            ci,
        ),
        "ldft_gto_v7_pgg_nmr_rks": (
            [
                vp, dp, ci, dp, dp, dp, ci, cd, ci, cd, ci, dp, dp, dp,
            ],
            ci,
        ),
        "ldft_gto_thc_v7_response_rks": (
            [
                vp, vp, dp, ci, ci, dp, ci, dp, dp, dp, dp, dp, dp, ci, dp, dp, ci,
                cd, cd, cd, cd, ci, cd, ci, ci, ci, ci, ci, ci,
                ip, dp, ci, dp, ip,
                dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp,
            ],
            ci,
        ),
        "ldft_gto_v8_nmr_response": (
            [
                vp, dp, ci, ci, dp, ci, dp, dp, dp, dp, dp, dp, dp, ci, dp, dp, ci,
                cd, cd, cd, cd, ci, cd, ci, ci, ci, ci, ci, ci,
                dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp,
            ],
            ci,
        ),
        "ldft_gto_v8_thc_response_rks": (
            [
                vp, vp, dp, ci, ci, dp, ci, dp, dp, dp, dp, dp, dp, ci, dp, dp, ci,
                cd, cd, cd, cd, ci, cd, ci, ci, ci, ci, ci, ci,
                ip, dp, ci, dp, ip,
                dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp,
            ],
            ci,
        ),
    }

    # Each v9 kernel extends the corresponding ABI with a final per-call eta.
    for name in (
        "ldft_gto_v72_corr", "ldft_gto_thc_v72_corr", "ldft_gto_v8_corr_uks", "ldft_gto_thc_v8_corr_uks",
        "ldft_gto_v8_nmr_response", "ldft_gto_v8_thc_response_rks",
    ):
        args, ret = optional_sigs[name]
        optional_sigs[name.replace("v72", "v9").replace("v8", "v9")] = (args + [cd], ret)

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


def _screened_api(c_lib, name: str, mr_eta: float):
    """Use v9 for nonzero eta only. Never fall through to an unscreened library."""
    if mr_eta == 0.0:
        return getattr(c_lib, name, None)
    symbol = name.replace("v72", "v9").replace("v8", "v9")
    fn = getattr(c_lib, symbol, None)
    if fn is None:
        raise NotImplementedError(f"{symbol} is not compiled in this libloupdft.so")
    return lambda *args: fn(*args, float(mr_eta))


def _check_v7(rc: int, c_lib, where: str) -> None:
    if rc != 0:
        msg = c_lib.ldft_last_error()
        text = msg.decode("utf-8", errors="replace") if msg else f"error code {rc}"
        raise RuntimeError(f"{where} failed ({rc}): {text}")


def _build_pyscf_grids(mol, level: int):
    """Build and return full PySCF Becke Grids object (preserving atm_idx & quadrature_weights)."""
    from pyscf import dft

    from .gto_scf import _build_distributed_grid

    grids = dft.gen_grid.Grids(mol)
    grids.level = int(level)
    _build_distributed_grid(grids)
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


_MR_MODE_SET = ("diff", "ring", "ring_diff", "log_rpa", "none")


def _resolve_mr_mode(mode: str) -> str:
    key = str(mode).strip().lower()
    if key not in _MR_MODE_SET:
        raise ValueError(f"Invalid mr_mode={mode!r}; expected one of {_MR_MODE_SET}")
    return key


def _resolve_sosex_mode(mode) -> int:
    if isinstance(mode, bool):
        return 1 if mode else 0
    if isinstance(mode, (int, np.integer)):
        if int(mode) not in (0, 1):
            raise ValueError(f"Invalid unpaired_sosex int: {mode!r}; expected 0 or 1")
        return int(mode)
    key = str(mode).strip().lower()
    if key not in _SOSEX_MODE_MAP:
        raise ValueError(f"Invalid unpaired_sosex={mode!r}; expected 'none'/'off' or 'vh_res_w2'/True")
    return _SOSEX_MODE_MAP[key]


def _mr_mode_to_c_int(mr_mode: str) -> int:
    if mr_mode == "log_rpa":
        return _V72_MR_MODE_LOG_RPA
    if mr_mode == "ring_diff":
        return _V72_MR_MODE_RING_DIFF
    return _V72_MR_MODE_LEGACY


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
        ec_sosex=float(out_e[6]) if out_e.size >= 7 else 0.0,
        t_grid=float(out_t[0]),
        t_bia=float(out_t[1]),
        t_dyson=float(out_t[2]),
        t_mros=float(out_t[3]),
    )


def _v7_last_stats(fit_j: DensityFit) -> dict[str, Any]:
    """Fetch detailed C++ v7 correlation telemetry from the most recent correlation call on `fit_j`."""
    c_lib = _bind_v7_api(_raw_lib())
    fn = getattr(c_lib, "ldft_gto_v7_last_stats", None)
    if fn is None or fit_j is None or getattr(fit_j, "_h", None) is None:
        return {}
    td = np.zeros(14, dtype=np.float64)
    ci = np.zeros(12, dtype=np.int32)
    hw = np.zeros(5, dtype=np.uint64)
    rc = fn(
        fit_j._h,
        _ptr(td),
        14,
        _ptr(ci, "i"),
        12,
        hw.ctypes.data_as(ctypes.POINTER(ctypes.c_ulonglong)),
        5,
    )
    _check_v7(rc, c_lib, "ldft_gto_v7_last_stats")
    pgg_names = {0: "none", 1: "tile_lr_a", 2: "cached_b", 3: "slab_b"}
    solver_names = {0: "unset", 1: "cholesky_trsm", 2: "cholesky_inv", 3: "syevd"}
    return {
        "timings": {
            "t_grid": float(td[0]),
            "t_bia": float(td[1]),
            "t_dyson": float(td[2]),
            "t_mros": float(td[3]),
            "t_thc_ao_build": float(td[4]),
            "t_vfac": float(td[5]),
            "t_pi0": float(td[6]),
            "t_pi0_factor": float(td[7]),
            "t_x_build": float(td[8]),
            "t_syevd": float(td[9]),
            "t_trace": float(td[10]),
            "t_drpa": float(td[11]),
            "t_pgg_setup": float(td[12]),
            "t_pgg_eval": float(td[13]),
        },
        "counts": {
            "nbatches": int(ci[0]),
            "bmax": int(ci[1]),
            "ntau": int(ci[2]),
            "ri_panels": int(ci[3]),
            "ri_passes": int(ci[4]),
            "pgg_method_id": int(ci[5]),
            "pgg_method": pgg_names.get(int(ci[5]), str(int(ci[5]))),
            "pgg_n_act": int(ci[6]),
            "pgg_r_used": int(ci[7]),
            "pgg_r_cap": int(ci[8]),
            "thc_nmu": int(ci[9]),
            "thc_solver_mode_id": int(ci[10]),
            "thc_solver_mode": solver_names.get(int(ci[10]), str(int(ci[10]))),
            "tiled_ri": bool(ci[11]),
        },
        "arena_hw_bytes": {
            "start": int(hw[0]),
            "grid": int(hw[1]),
            "bia": int(hw[2]),
            "dyson": int(hw[3]),
            "mros": int(hw[4]),
        },
    }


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
    mr_mode_int: int = _V72_MR_MODE_LEGACY,
    mr_eta: float = 0.0,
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
    if int(mr_mode_int) != _V72_MR_MODE_LEGACY or mr_eta != 0.0:
        fn = _screened_api(c_lib, "ldft_gto_v72_corr", mr_eta)
        if fn is None:
            raise NotImplementedError("ldft_gto_v72_corr is not compiled in this libloupdft.so")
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
        _check_v7(rc, c_lib, "ldft_gto_v72_corr")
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
    mr_mode_int: int = _V72_MR_MODE_LEGACY,
    s_ao: np.ndarray | None = None,
    sosex_mode: int = 0,
    mr_eta: float = 0.0,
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
    out_e = np.zeros(7, dtype=np.float64)
    out_t = np.zeros(4, dtype=np.float64)
    if int(sosex_mode) != 0 or mr_eta != 0.0:
        fn = _screened_api(c_lib, "ldft_gto_v8_corr_uks", mr_eta)
        if fn is None:
            raise NotImplementedError("ldft_gto_v8_corr_uks is not compiled in this libloupdft.so")
        s_f = None if s_ao is None else np.asfortranarray(s_ao, dtype=np.float64)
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
            _opt_ptr(s_f),
            int(sosex_mode),
            _ptr(out_e),
            _ptr(out_t),
        )
        _check_v7(rc, c_lib, "ldft_gto_v8_corr_uks")
        return _pack_corr_out(out_e, out_t)
    if int(mr_mode_int) != _V72_MR_MODE_LEGACY:
        fn = getattr(c_lib, "ldft_gto_v72_corr_uks", None)
        if fn is None:
            raise NotImplementedError("ldft_gto_v72_corr_uks is not compiled in this libloupdft.so")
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
        _check_v7(rc, c_lib, "ldft_gto_v72_corr_uks")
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
    mr_mode_int: int = _V72_MR_MODE_LEGACY,
    mr_eta: float = 0.0,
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
    if int(mr_mode_int) != _V72_MR_MODE_LEGACY or mr_eta != 0.0:
        fn = _screened_api(c_lib, "ldft_gto_thc_v72_corr", mr_eta)
        if fn is None:
            raise NotImplementedError("ldft_gto_thc_v72_corr is not compiled in this libloupdft.so")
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
        _check_v7(rc, c_lib, "ldft_gto_thc_v72_corr")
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
    mr_mode_int: int = _V72_MR_MODE_LEGACY,
    s_ao: np.ndarray | None = None,
    sosex_mode: int = 0,
    mr_eta: float = 0.0,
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
    out_e = np.zeros(7, dtype=np.float64)
    out_t = np.zeros(4, dtype=np.float64)
    if int(sosex_mode) != 0 or mr_eta != 0.0:
        fn = _screened_api(c_lib, "ldft_gto_thc_v8_corr_uks", mr_eta)
        if fn is None:
            raise NotImplementedError("ldft_gto_thc_v8_corr_uks is not compiled in this libloupdft.so")
        s_f = None if s_ao is None else np.asfortranarray(s_ao, dtype=np.float64)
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
            _opt_ptr(s_f),
            int(sosex_mode),
            _ptr(out_e),
            _ptr(out_t),
        )
        _check_v7(rc, c_lib, "ldft_gto_thc_v8_corr_uks")
        return _pack_corr_out(out_e, out_t)
    if int(mr_mode_int) != _V72_MR_MODE_LEGACY:
        fn = getattr(c_lib, "ldft_gto_thc_v72_corr_uks", None)
        if fn is None:
            raise NotImplementedError("ldft_gto_thc_v72_corr_uks is not compiled in this libloupdft.so")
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
        _check_v7(rc, c_lib, "ldft_gto_thc_v72_corr_uks")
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
    e_c_sosex: float = 0.0
    e_solv: float = 0.0
    e_emb: float = 0.0


# Experimental restricted-RI window. Exchange uses the physical
# two signed ITYH scales even though its RI representation is a single pack.
_V10_F = 2.6 / np.sqrt(2.0)
_V10_X = (0.45**-2 + _V10_F**-2)**-0.5


def _window_contact_beta(a_sr, x_lo, omega_lo, omega_hi):
    # Spin-paired local-field ansatz inspired by PGG (PRL 76, 1212, 1996);
    # project 1 - a(q)/2 on the MR Coulomb potential at r12=0. Not a PGG
    # kernel. a(q)=1-(1-a_sr)*(g_f-g_x), g_s=exp(-q^2/(4*s^2)); the radial
    # Coulomb weight cancels q^2. The external OS vertices stay bare.
    def overlap(u, v):
        return (u**-2 + v**-2)**-0.5

    f = omega_hi / np.sqrt(2.0)
    x = overlap(x_lo, f)
    area = (overlap(omega_hi, f) - overlap(omega_hi, x)
            - overlap(omega_lo, f) + overlap(omega_lo, x))
    return float(0.5 + 0.5 * (1.0 - a_sr) * area / (omega_hi - omega_lo))


def _v10_contact_beta():
    return _window_contact_beta(0.5, 0.45, 0.45, 2.60)


_V10 = dict(a_sr=0.5, omega_x=_V10_X, delta_srx=-0.5, omega_f=_V10_F,
            omega_lo=0.45, omega_hi=2.60, c_mr_os=1.0, sigma2=0., mr_mode="log_rpa",
            mr_beta=_v10_contact_beta(), mr_eta=0., fxc_mode=-1, unpaired_sosex="none", srx_fit_mode="common",
            lr_compress=0., exchange_residual_tol=None, use_thc="off", for_response=True,
            # -1 enables FP32 in standalone RI but maps to FP64 in NMR.
            unrestricted=False, solvent=None, embedding=None, ozaki_slices=0)
# Opt-in relaxed numerics for shieldings (v10(mol, fast=True)); the model is unchanged.
_V10_FAST = dict(grid_level=1, nomega=10, conv_tol=1e-6, conv_tol_grad=1e-4)
_V10_FAST_TOL = 1e-5



class TenXCV7:
    """Native GPU molecular TenXC engine. Use ``TenXCV7.v10(mol)`` for closed-shell v10."""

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
        mr_beta: float = 1.0,
        mr_eta: float = 0.0,
        unpaired_sosex: str | bool | int = "none",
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
        exchange_residual_tol: float | None = None,
        conv_tol: float = 1e-8,
        conv_tol_grad: float | None = None,
        max_cycle: int = 80,
        level_shift: float = 0.0,
        ozaki_slices: int = -1,
        single_switch: float | None = 1e-4,
        use_thc: str | bool = "auto",
        unrestricted: bool | None = None,
        for_response: bool = False,
        delta_srx: float = 0.0,
        omega_f: float = 0.0,
        srx_fit_mode: str = "direct",
        solvent=None,
        embedding=None,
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
        self.mr_beta = float(mr_beta)
        self.mr_eta = float(mr_eta)
        _sosex_id = _resolve_sosex_mode(unpaired_sosex)
        self.unpaired_sosex = "vh_res_w2" if _sosex_id == 1 else "none"
        self.delta_srx = float(delta_srx)
        self.omega_f = float(omega_f)
        if not np.isfinite(self.delta_srx) or not np.isfinite(self.omega_f):
            raise ValueError(f"delta_srx and omega_f must be finite, got {delta_srx!r}, {omega_f!r}")
        if self.delta_srx != 0.0 and self.omega_f <= 0.0:
            raise ValueError(f"Two-scale SR exchange (delta_srx={delta_srx!r}) requires omega_f > 0, got {omega_f!r}")
        srx_mode = str(srx_fit_mode).strip().lower()
        if srx_mode not in ("direct", "dense", "common"):
            raise ValueError(f"srx_fit_mode must be 'direct', 'dense' or 'common', got {srx_fit_mode!r}")
        self.srx_fit_mode = srx_mode
        self._v10 = srx_mode == "common"
        self._fast = False  # set by v10(fast=True)/v11: relaxed SCF polish, FP32 correlation, response tol
        self._v11 = False  # set by tenxc_v11: allows mean-field-only response
        self._shared_grids = None  # internal v11 hook: reuse an already-centred SCF grid across levels
        self._grid_builder = None  # internal v11 hook: custom centred grid builder
        self._gpu_grid_builder = None  # internal v11 hook: (mol, fit_j) -> Grids using GPU Becke weights
        self._window_pre = None  # internal v11 hook: reuse (W_win, window_scale) from sibling level
        self._fp32_scf_only = False  # internal v11 hook: converge M-level SCF directly in FP32
        self._nmr_fast_opts = None  # tuple (f32_int3c, f32_giao_xc, v_rank_thr) for DensityFit
        self._fast_diis = False  # O(N^2 n_occ) DIIS commutator f @ co @ (ovlp @ co)^T
        self._fixed_gl_quad = False  # fixed tangent-mapped Gauss-Legendre imaginary-frequency quadrature
        self._cphf_verify = True  # False in v11: accept converged FP32 inner CPHF with FP64 fallback
        self._zvec_tol = None  # optional Z-vector tolerance override in fast mode
        self._validate_sigma2_consistency()
        self.fxc_mode = _resolve_fxc_mode(fxc_mode)
        self.pgg_rho_cut = float(pgg_rho_cut)
        self.auxbasis = auxbasis
        self.grid_level = int(grid_level)
        self.coarse_grid_level = None if coarse_grid_level is None else int(coarse_grid_level)
        self.coarse_switch = float(coarse_switch)
        self.dyson_grid_level = int(dyson_grid_level)
        self.nomega = int(nomega)
        self._validate_mr_beta_consistency()
        self.frozen_core = bool(frozen_core)
        self.lr_compress = float(lr_compress)
        # None: legacy split fits. Zero: retain every residual mode. Positive:
        # relative discarded AO-pair trace budget, NOT an energy or ppm tolerance.
        self.exchange_stats = None
        self.exchange_residual_tol = None if exchange_residual_tol is None else float(exchange_residual_tol)
        if self.exchange_residual_tol is not None:
            if not 0.0 <= self.exchange_residual_tol <= 1.0:
                raise ValueError("exchange_residual_tol must lie in [0, 1]")
            if not (0.0 < self.a_sr < 1.0 and self.omega_x > 0 and self.lr_compress >= 0):
                raise ValueError("combined exchange requires 0 < a_sr < 1, omega_x > 0 and lr_compress >= 0")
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
        self.for_response = bool(for_response)
        self.solvent = solvent
        self.embedding = embedding
        if self._v10:
            self._validate_v10()
        self._last_e_solv: float = 0.0
        self._last_e_emb: float = 0.0

        self.auxmol_j = None
        self.auxmol_x = None
        self.fit_j: DensityFit | None = None
        self.fit_x: DensityFit | None = None
        self.fit_xf: DensityFit | None = None
        self._scf_grids_val = None
        self._coarse_grids = None
        self._on_grid = None
        self._dyson_grids_val = None
        self._dyson_pts_val: np.ndarray | None = None
        self._grid_executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._scf_grid_fut: concurrent.futures.Future | None = None
        self._dyson_grid_fut: concurrent.futures.Future | None = None
        self._grid_t0: float = 0.0
        self._hcore: np.ndarray | None = None
        self._ovlp: np.ndarray | None = None
        self.h: np.ndarray | None = None
        self.s: np.ndarray | None = None
        self._enuc: float = 0.0
        self._t_build: float = 0.0
        self._build_timings: dict[str, float] = {}
        self._unpack_j_mb: int = 256
        self._unpack_x_mb: int = 128
        self._fit_j_arena_bytes: int = 0
        self._fit_j_response_ready: bool = False
        self._fit_j_corr_decoupled: bool = False
        self._fit_x_arena_bytes: int = 0
        self._fit_x_response_ready: bool = False
        # Unified planner caches (single int2c2e/eigh for W_x and screened pair counts)
        self._wfit_x_cache: np.ndarray | None = None
        self._naux_eff_x: int = 0
        self._np_res_j: int | None = None
        self._np_res_x: int | None = None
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
        self._kref_j_age = 0
        self._kref_x_age = 0
        self._kref_xf_age = 0
        self._kref_uks = None
        self._vref_uks = None
        self._kref_uks_pending = False
        self._vref_uks_pending = False
        self._kref_uks_age: dict[str, int] = {}
        self._scf_profile: dict[str, Any] = {}

        # Converged state (populated by kernel() / run_scf_only())
        self.mo_coeff: Any = None
        self.mo_energy: Any = None
        self.mo_occ: Any = None
        self.e_scf: float = 0.0
        self.e_tot: float = 0.0
        self.converged: bool = False
        self.used_thc: bool = False
        self.corr_backend: str = ""
        self.last_scf_grad_max: float = 0.0
        self.last_profile: dict[str, Any] = {}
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

    @classmethod
    def v7_2(cls, mol, **kwargs) -> TenXCV7:
        """Preset for TenXC v7.2 flagship default (v7.1 physics on the accelerated/exact-response v7.2 engine)."""
        return cls.v7_1(mol, **kwargs)

    @classmethod
    def v7_2_tm(cls, mol, **kwargs) -> TenXCV7:
        """Preset for TenXC v7.2-TM (zero-sigma^2 ring_diff = R_OS(V_hi) - R_OS(V_lo) + Iso-PGG; 3d-TM specialist)."""
        defaults: dict[str, Any] = dict(
            a_sr=0.25,
            omega_x=0.38,
            omega_lo=0.52,
            omega_hi=2.20,
            c_mr_os=1.0,
            sigma2=0.0,
            mr_mode="ring_diff",
            fxc_mode="iso_pgg",
        )
        defaults.update(kwargs)
        return cls(mol, **defaults)

    @classmethod
    def v8(cls, mol, **kwargs) -> TenXCV7:
        """Preset for TenXC v8 (universal molecular functional: Log-RPA OS-MR + virtual-hole LR-AC-SOSEX + Iso-PGG).

        Combines strictly-concave cross-spin Log-RPA opposite-spin mid-range correlation
        (mr_beta=0.85, zero sigma^2, universal beta-scaled 3D-UEG complement; Perdew & Wang,
        PRB 45, 13244 (1992); Wang & Perdew, PRB 43, 8911 (1991); Toulouse, Colonna & Savin,
        PRA 70, 062505 (2004)) with strict O(N^3) symmetric virtual-hole unpaired-spin
        LR-AC-SOSEX (unpaired_sosex='vh_res_w2'; Gruneis et al., JCP 131, 154115 (2009);
        Amos & Hall, Proc. R. Soc. A 263, 483 (1961)) and Iso-PGG LR response
        (Petersilka, Gossmann & Gross, PRL 76, 1212 (1996)).
        """
        defaults: dict[str, Any] = dict(
            a_sr=0.40,
            omega_x=0.35,
            omega_lo=0.45,
            omega_hi=2.60,
            c_mr_os=1.0,
            sigma2=0.0,
            mr_mode="log_rpa",
            mr_beta=0.85,
            unpaired_sosex="vh_res_w2",
            fxc_mode="iso_pgg",
        )
        defaults.update(kwargs)
        return cls(mol, **defaults)

    @classmethod
    def v9(cls, mol, *, mr_eta: float, **kwargs) -> TenXCV7:
        """Experimental screened v8 with matched UEG complement; eta=0 recovers v8.

        The positive bound 9/32 guarantees strict concavity. We also impose
        its negative mirror as an experimental range, not a curvature limit.
        Nonzero eta is matched only at beta=.85 and cutoffs (.45, 2.60).
        """
        return cls.v8(mol, mr_eta=mr_eta, **kwargs)

    @classmethod
    def v10(cls, mol, *, fast=False, **kwargs) -> TenXCV7:
        """TenXC v10: closed-shell all-electron energies and correlated GIAO shieldings.

        Uses the supplied PySCF molecule and orbital basis as-is on one GPU.
        For the one-call NMR defaults use ``loupdft.molecular_nmr.shielding``
        with ``xc="tenxc-v10", device="native"``. For an explicit molecule,
        choose ``auxbasis="def2-universal-jkfit"`` to match that driver's fit.

        Use a context manager and read results before closing. Rebuild and rerun
        SCF after changing the molecule, auxiliary basis or grid levels.
        See ``docs/tenxc.md`` for the energy model and response tolerances.

        ``fast=True`` relaxes the numerics for shieldings, not the model: grid
        level 1, 10 frequencies, SCF 1e-6 Ha / 1e-4 (single FP64 polish + extra
        DIIS step without the second stationarity recheck), FP32 correlated
        contractions, CPHF certified to 1e-5, and inner FP32 Z solves to 1e-4
        (falling back to FP64 certification if inner PCG does not converge).
        Explicit keywords win.
        """
        if "srx_fit_mode" in kwargs:
            raise ValueError("TenXC v10 requires its common Coulomb fit")
        tx = cls(mol, **(_V10 | (_V10_FAST if fast else {}) | kwargs))
        tx._fast = bool(fast)
        return tx

    def _v10_grid_spec(self):
        return self.grid_level, self.coarse_grid_level, self.dyson_grid_level, self.auxbasis

    def _validate_v10(self, *, reuse=False):
        from .gto_mgpu import parse_gpus

        for key, value in _V10.items():
            if getattr(self, key) != value:
                raise ValueError(f"TenXC v10 requires {key}={value!r}")
        if self.mol.spin or self.mol.nelectron % 2 or self.mol.has_ecp() or self.nomega <= 0:
            raise ValueError("TenXC v10 requires closed-shell all-electron RKS and positive quadrature order")
        if self.max_cycle <= 0 or not all(np.isfinite(t) and t > 0 for t in (self.conv_tol, self.conv_tol_grad)):
            raise ValueError("TenXC v10 requires positive finite SCF tolerances and a positive cycle limit")
        if len(parse_gpus(None)) > 1:
            raise NotImplementedError("TenXC v10 requires a single GPU")
        if reuse and self.fit_j is not None:
            # Exclude mutable operator origins from the AO/geometry fingerprint.
            from pyscf.gto.mole import PTR_ENV_START

            mol, private = self.mol, self._integral_mol
            if self._grid_spec != self._v10_grid_spec():
                raise RuntimeError("TenXC v10 grid or auxiliary basis changed; rebuild and rerun SCF")
            if (mol is not self._input_mol or mol.cart != private.cart or mol.charge != private.charge
                    or not np.array_equal(mol._atm, private._atm)
                    or not np.array_equal(mol._bas, private._bas)
                    or not np.array_equal(mol._env[PTR_ENV_START:], self._input_data)):
                raise RuntimeError("TenXC v10 molecule or AO basis changed; rebuild and rerun SCF")

    @classmethod
    def v8_tm(cls, mol, **kwargs) -> TenXCV7:
        """Preset for TenXC v8-TM (3d transition-metal specialist: canonical mr_beta=1.00 Log-RPA OS-MR + 1A-i).

        Uses canonical mr_beta=1.00 strictly-concave Log-RPA OS-MR screening with a_sr=0.45,
        omega_x=0.28, unpaired_sosex='vh_res_w2', and Iso-PGG LR response for high-spin/low-spin
        and ligand-dissociation accuracy across 3d transition-metal complexes.
        """
        defaults: dict[str, Any] = dict(
            a_sr=0.45,
            omega_x=0.28,
            omega_lo=0.45,
            omega_hi=2.60,
            c_mr_os=1.0,
            sigma2=0.0,
            mr_mode="log_rpa",
            mr_beta=1.00,
            unpaired_sosex="vh_res_w2",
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
                f"Use sigma2={V7_DIFF_SIGMA2}, mr_mode='none', or mr_mode='ring'/'ring_diff'/'log_rpa'."
            )

    def _validate_mr_beta_consistency(self) -> None:
        """Guard universal Log-RPA mr_beta > 0 so SCF xc_sr_v7 and post-SCF/response kernels never diverge."""
        if not abs(self.mr_eta) < 9.0 / 32.0:
            raise ValueError("mr_eta must be finite and satisfy |mr_eta| < 9/32")
        if self.mr_eta != 0.0:
            if self.nomega <= 0 or self.sigma2 != 0.0:
                raise ValueError("nonzero mr_eta requires nomega > 0 and sigma2=0")
            if self.fxc_mode not in (-1, 0, 1):
                raise ValueError("nonzero mr_eta does not support legacy one-point LR-UEG kernels")
        if self.mr_eta != 0.0 and (
            not self._mr_log_rpa_active or not np.isfinite(self.c_mr_os)
            or (self.mr_beta, self.omega_lo, self.omega_hi) != (0.85, 0.45, 2.60)
        ):
            raise ValueError(
                "nonzero mr_eta requires active mr_mode='log_rpa', mr_beta=0.85, omega_lo=0.45, omega_hi=2.60"
            )
        if self.mr_mode == "log_rpa":
            if not np.isfinite(self.mr_beta) or self.mr_beta <= 0.0:
                raise ValueError(f"TenXCV7 mr_mode='log_rpa' requires finite mr_beta > 0.0, got {self.mr_beta!r}")

    @property
    def sosex_mode(self) -> int:
        """Resolved C-API integer enum for unpaired_sosex (re-validated dynamically on post-init mutation)."""
        return _resolve_sosex_mode(self.unpaired_sosex)

    @property
    def _k_j_scale(self) -> float:
        """Only the split representation contracts K on the Hartree fit."""
        return self.a_sr if self.exchange_residual_tol is None and self.srx_fit_mode != "common" else 0.0

    @property
    def _two_scale_active(self) -> bool:
        return self.delta_srx != 0.0 and self.omega_f > 0.0

    @property
    def _split_srx(self) -> bool:
        """Only a separate erfc K needs a third fit. XC always uses the physical scales."""
        return self._two_scale_active and self.srx_fit_mode != "common"

    @property
    def _mr_ring_active(self) -> bool:
        return self.mr_mode == "ring" and self.alpha_mr_ring > 0.0 and self.omega_hi > self.omega_lo

    @property
    def _mr_ring_diff_active(self) -> bool:
        return self.mr_mode == "ring_diff" and self.c_mr_os != 0.0 and self.omega_hi > self.omega_lo

    @property
    def _mr_log_rpa_active(self) -> bool:
        return self.mr_mode == "log_rpa" and self.c_mr_os != 0.0 and self.omega_hi > self.omega_lo

    @property
    def sosex_mode(self) -> int:
        return _resolve_sosex_mode(getattr(self, "unpaired_sosex", "none"))

    @property
    def _v72_mr_mode_int(self) -> int:
        if self.mr_mode == "log_rpa":
            return _V72_MR_MODE_LOG_RPA
        if self.mr_mode == "ring_diff":
            return _V72_MR_MODE_RING_DIFF
        return _V72_MR_MODE_LEGACY

    def _sync_v72_xc(self, fit: DensityFit | None = None) -> None:
        """Apply opt-in TenXC v7.2/v8 XC state (two-scale SR exchange + ring_diff/log_rpa complement) on `fit`."""
        self._validate_mr_beta_consistency()
        target = self.fit_j if fit is None else fit
        if target is None:
            return
        dx = self.delta_srx if self._two_scale_active else 0.0
        omf = self.omega_f if self._two_scale_active else 0.0
        if self._mr_log_rpa_active and self.mr_eta != 0.0:
            target.set_v9_xc(dx, omf, self.mr_eta)
        elif self._mr_log_rpa_active:
            target.set_v8_xc(dx, omf, _V72_MR_MODE_LOG_RPA, self.mr_beta)
        elif self._mr_ring_diff_active:
            target.set_v72_xc(dx, omf, _V72_MR_MODE_RING_DIFF)
        else:
            target.set_v72_xc(dx, omf, _V72_MR_MODE_LEGACY)

    @property
    def _xc_omega_hi(self) -> float:
        """Signed omega_c_hi passed to xc_sr_v7 kernels (>0 diff/ring_diff/log_rpa, <0 MR-OS-Ring, 0 none)."""
        if self.mr_mode == "none" or self.omega_hi <= 0.0:
            return 0.0
        if self.mr_mode == "ring":
            return -abs(self.omega_hi) if self._mr_ring_active else 0.0
        if self.mr_mode == "ring_diff":
            return abs(self.omega_hi) if self._mr_ring_diff_active else 0.0
        if self.mr_mode == "log_rpa":
            return abs(self.omega_hi) if self._mr_log_rpa_active else 0.0
        return abs(self.omega_hi)

    @property
    def _xc_c_mr_os(self) -> float:
        """Coupling parameter passed as c_mr_os to xc_sr_v7 kernels (c_mr_os for diff/ring_diff/log_rpa, alpha for ring)."""
        if self.mr_mode == "none" or self.omega_hi <= 0.0:
            return 0.0
        if self.mr_mode == "ring":
            return self.alpha_mr_ring if self._mr_ring_active else 0.0
        if self.mr_mode == "ring_diff":
            return self.c_mr_os if self._mr_ring_diff_active else 0.0
        if self.mr_mode == "log_rpa":
            return self.c_mr_os if self._mr_log_rpa_active else 0.0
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
        if self.mr_mode == "log_rpa":
            return abs(self.omega_hi) if self._mr_log_rpa_active else 0.0
        return abs(self.omega_hi)

    @property
    def _corr_sigma2(self) -> float:
        """Parameter passed in sigma2 slot to post-SCF RI/THC/NMR kernels (>0 diff, -alpha ring, mr_beta log_rpa, 0 ring_diff/none)."""
        if self._mr_ring_active:
            return -abs(self.alpha_mr_ring)
        if self.mr_mode == "log_rpa":
            self._validate_mr_beta_consistency()
            return self.mr_beta
        if self.mr_mode == "ring_diff" or self.mr_mode == "none":
            return 0.0
        return self.sigma2

    @property
    def _corr_mr_weight(self) -> float:
        """Weight multiplying corr['ec_mr_os'] in e_tot (c_mr_os for diff/ring_diff/log_rpa, 1.0 for ring, 0.0 for none)."""
        if self.mr_mode == "none" or self.omega_hi <= 0.0:
            return 0.0
        if self.mr_mode == "ring":
            return 1.0 if self._mr_ring_active else 0.0
        if self.mr_mode == "ring_diff":
            return self.c_mr_os if self._mr_ring_diff_active else 0.0
        if self.mr_mode == "log_rpa":
            return self.c_mr_os if self._mr_log_rpa_active else 0.0
        return self.c_mr_os

    def _shutdown_grid_futures(self) -> None:
        """Join and release any background grid-build executor cleanly."""
        ex = self._grid_executor
        self._grid_executor = None
        self._scf_grid_fut = None
        self._dyson_grid_fut = None
        if ex is not None:
            try:
                ex.shutdown(wait=True)
            except Exception:
                pass

    def _ensure_scf_grids(self):
        """Join background fine SCF grid build if still in flight."""
        fut = self._scf_grid_fut
        if fut is not None:
            t0 = time.perf_counter()
            self._scf_grids_val = fut.result()
            self._scf_grid_fut = None
            self._build_timings["t_grids_scf_wait"] = self._build_timings.get("t_grids_scf_wait", 0.0) + (
                time.perf_counter() - t0
            )
            if self._dyson_grid_fut is None and self._grid_executor is not None:
                self._build_timings["t_grids_cpu"] = time.perf_counter() - self._grid_t0
                self._grid_executor.shutdown(wait=False)
                self._grid_executor = None
        return self._scf_grids_val

    def _ensure_dyson_grids(self):
        """Join background Dyson grid build if still in flight and assemble (npts, 4) array."""
        fut = self._dyson_grid_fut
        if fut is not None:
            t0 = time.perf_counter()
            dyson_g = fut.result()
            self._dyson_grid_fut = None
            pts = np.empty((dyson_g.weights.size, 4), dtype=np.float64)
            pts[:, :3] = dyson_g.coords
            pts[:, 3] = dyson_g.weights
            self._dyson_grids_val = dyson_g
            self._dyson_pts_val = np.ascontiguousarray(pts, dtype=np.float64)
            self._build_timings["t_grids_dyson_wait"] = self._build_timings.get("t_grids_dyson_wait", 0.0) + (
                time.perf_counter() - t0
            )
            if self._scf_grid_fut is None and self._grid_executor is not None:
                self._build_timings["t_grids_cpu"] = time.perf_counter() - self._grid_t0
                self._grid_executor.shutdown(wait=False)
                self._grid_executor = None
        return self._dyson_grids_val

    @property
    def _scf_grids(self):
        return self._ensure_scf_grids()

    @_scf_grids.setter
    def _scf_grids(self, val):
        self._scf_grid_fut = None
        self._scf_grids_val = val

    @property
    def grids(self):
        """SCF quadrature in the input frame, not the private London frame."""
        if self._v10:
            self._validate_v10(reuse=True)
        grid = self._ensure_scf_grids()
        if not self._v10 or grid is None:
            return grid
        from copy import copy

        public = copy(grid)
        public.mol = self.mol
        public.coords = grid.coords + self._giao_origin
        # PySCF can share a grid between SCF and correlation. A caller may
        # edit a returned grid in-place; never expose its quadrature arrays.
        for key, value in vars(grid).items():
            if key != "coords" and isinstance(value, np.ndarray):
                setattr(public, key, value.copy())
        return public

    @property
    def auxmol(self):
        """Alias for ``auxmol_j`` so ``Embedding`` far-field RI binds directly to ``TenXCV7``."""
        return self.auxmol_j

    @grids.setter
    def grids(self, val):
        if self._v10:
            raise NotImplementedError("TenXC v10 requires its internal molecular quadrature")
        self._scf_grid_fut = None
        self._scf_grids_val = val

    @property
    def _dyson_grids(self):
        return self._ensure_dyson_grids()

    @_dyson_grids.setter
    def _dyson_grids(self, val):
        self._dyson_grid_fut = None
        self._dyson_grids_val = val

    @property
    def _dyson_pts(self) -> np.ndarray | None:
        self._ensure_dyson_grids()
        return self._dyson_pts_val

    @_dyson_pts.setter
    def _dyson_pts(self, val: np.ndarray | None):
        self._dyson_grid_fut = None
        self._dyson_pts_val = val

    def _clear_v10_result(self):
        self.result = self.mo_coeff = self.mo_energy = self.mo_occ = None
        self.converged = self.used_thc = False
        self.e_scf = self.e_tot = self.last_scf_grad_max = 0.0
        self.corr_backend = ""
        self.last_profile = {}

    def close(self):
        self._shutdown_grid_futures()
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
        self._fit_j_corr_decoupled = False
        self._on_grid = None
        self._wfit_x_cache = None
        self._naux_eff_x = 0
        self._np_res_j = None
        self._np_res_x = None
        if self._v10:
            self._clear_v10_result()
            self._scf_grids_val = self._coarse_grids = self._dyson_grids_val = self._dyson_pts_val = None
            self.auxmol_j = self.auxmol_x = self._centred_mol = self._input_mol = None
            self.h = self._hcore = self.s = self._ovlp = self._orth_inv = None
            self._grid_spec = self._input_data = self._giao_origin = None
            self._scf_profile = {}
            self._build_timings = {}
            self._t_build = self._enuc = 0.0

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
        if not self._split_srx:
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

    @property
    def _integral_mol(self):
        return self._centred_mol if self._v10 else self.mol

    def _make_fit_auxmol(self):
        from pyscf import df as pyscf_df
        from .gto_scf import _make_auxmol

        mol = self._integral_mol
        auxb = self.auxbasis or pyscf_df.make_auxbasis(mol, mp2fit=True)
        if self.for_response and not mol.has_ecp() and np.all(mol.atom_charges() > 0):
            return _make_auxmol(mol, auxb)
        return pyscf_df.make_auxmol(mol, auxbasis=auxb)

    def _ensure_fit_xf(self, *, for_response: bool = True) -> None:
        """Lazily build two-scale `fit_xf` when needed (no-op when delta_srx == 0)."""
        if not self._split_srx:
            return
        if self.fit_xf is not None and (not for_response or self._fit_xf_response_ready):
            return
        if self.auxmol_j is None:
            self.auxmol_j = self._make_fit_auxmol()
        self._build_fit_xf(for_response=for_response)

    def _release_fit_x(self, *, drain_pool: bool = True) -> None:
        """Close fit_x (and optionally drain pooled transient devices) to reclaim GPU VRAM.

        Preserves the CPU-side `self._wfit_x_cache` and `self._np_res_x` so any subsequent
        `_ensure_fit_x(for_response=True)` rehydrates without repeating `int2c2e` or `eigh`.
        """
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

    def _prepare_planner_cache(self, m_x_pre: np.ndarray | None = None) -> None:
        """Compute range-metric W_x eigenbasis and screened AO pair counts ONCE for planning and construction."""
        from .gto import _screened_fit_pairs, shells_from_mol

        t0 = time.perf_counter()
        aux_j = int(self.auxmol_j.nao)
        aux_x = int(self.auxmol_x.nao)
        if self.exchange_residual_tol is not None:
            # Native LR eigensolve; retain the complete common auxiliary shell space.
            self._naux_eff_x = aux_x
        elif self._naux_eff_x <= 0 or (self.lr_compress > 0.0 and self._wfit_x_cache is None):
            if self.lr_compress > 0.0:
                if m_x_pre is not None and m_x_pre.shape == (aux_x, aux_x):
                    m_x = m_x_pre
                elif self.omega_x != 0.0:
                    with self.auxmol_x.with_range_coulomb(self.omega_x):
                        m_x = self.auxmol_x.intor("int2c2e")
                else:
                    m_x = self.auxmol_x.intor("int2c2e")
                w_x, v_x = np.linalg.eigh(m_x)
                thr = max(float(self.lr_compress), 1.0e-9)
                keep = w_x > thr
                if not np.any(keep):
                    keep[-1] = True
                self._naux_eff_x = int(np.sum(keep))
                self._wfit_x_cache = np.ascontiguousarray((v_x[:, keep] / np.sqrt(w_x[keep])).T)
                del m_x, w_x, v_x
            else:
                self._naux_eff_x = aux_x
                self._wfit_x_cache = None

        if self._np_res_j is None or self._np_res_x is None:
            mol = self._integral_mol
            si, sd, e, c = shells_from_mol(mol)
            if self._np_res_j is None:
                _, ad_j, _, _ = shells_from_mol(self.auxmol_j)
                self._np_res_j, _ = _screened_fit_pairs(mol, si, sd, e, c, ad_j, aux_j)
            if self._np_res_x is None:
                if self._naux_eff_x == aux_j and self.auxmol_x is self.auxmol_j:
                    self._np_res_x = self._np_res_j
                else:
                    _, ad_x, _, _ = shells_from_mol(self.auxmol_x)
                    self._np_res_x, _ = _screened_fit_pairs(mol, si, sd, e, c, ad_x, self._naux_eff_x)
        self._build_timings["t_plan_metric"] = self._build_timings.get("t_plan_metric", 0.0) + (
            time.perf_counter() - t0
        )

    def _want_fit_x_f32(self, naux_eff_x: int, aux: int, b_eff_x: int, *, for_response: bool) -> bool:
        """Enable mixed-precision resident FP32 GPU + pinned FP64 host B_x for large compressed fits."""
        if for_response or self.lr_compress <= 0.0 or naux_eff_x >= aux:
            return False
        if b_eff_x < (256 << 20):
            return False
        if os.environ.get("LOUPDFT_GTO_STORE_B_F32", "1") == "0":
            return False
        if (os.environ.get("LOUPDFT_GTO_B_DEVICE_GIB") is not None) or (
            os.environ.get("LOUPDFT_GTO_HOST_B") is not None
        ):
            return False
        from .gto import _host_available_bytes

        host_avail = _host_available_bytes()
        # Require headroom for pinned FP64 bh_ (~b_eff_x) plus temporary bh_raw during flush_raw.
        return host_avail is None or host_avail >= int(2.6 * b_eff_x) + (1 << 30)

    def _estimate_fit_x_resident_bytes(self, room_b: int, *, for_response: bool = False) -> tuple[int, int, int, int, int]:
        """Return (resident_x, b_eff_x, work_x, stage_x, unpack_x_mb) using screened pairs & compressed rank."""
        n = int(self.mol.nao)
        ncart = int(self.mol.nao_cart())
        aux = int(self.auxmol_x.nao)
        naux_eff_x = int(self._naux_eff_x or aux)
        occ = max(1, max(self.mol.nelec) if self.unrestricted else self.mol.nelectron // 2)
        col = 4 * n * (n + 1)
        rcol_x = 8 * int(self._np_res_x) if self._np_res_x is not None else col
        row_map_x = (4 * (n * (n + 1) // 2) + 4 * (rcol_x // 8) + 4096) if rcol_x < col else 0

        user_unpack = os.environ.get("LOUPDFT_GTO_UNPACK_MB")
        if user_unpack:
            unpack_x_mb = int(float(user_unpack))
        elif self._v10:
            # The exchange view unpacks exactly the Coulomb owner's column blocks.
            unpack_x_mb = self._unpack_j_mb
        elif for_response:
            unpack_x_mb = 128 if n <= 150 else 256
        else:
            unpack_x_mb = 256 if (n >= 500 and room_b >= (8 << 30)) else 128
        unpack_x_mb = max(16, unpack_x_mb)
        u_cap = unpack_x_mb << 20
        pblk_x = max(1, min(naux_eff_x, u_cap // max(1, 8 * n * n)))
        u_bytes = min(u_cap, 8 * naux_eff_x * n * n)

        w_bytes = 8 * aux * naux_eff_x
        cubic = 8 * n * naux_eff_x * occ
        inc_k = (self.single_switch is not None) and (self.single_switch > 0.0)
        by_bytes = cubic if (inc_k and cubic <= (256 << 20)) else 0
        max_aux_l = max((int(self.auxmol_x.bas_angular(s)) for s in range(self.auxmol_x.nbas)), default=0)
        max_aux_ncart = (max_aux_l + 1) * (max_aux_l + 2) // 2
        b_eff_x = rcol_x * naux_eff_x + row_map_x
        use_f32_x = self._want_fit_x_f32(naux_eff_x, aux, b_eff_x, for_response=for_response)
        # In compressed flush_raw, pack_3c uses screened rcol_x and Ozaki INT8 flush needs ~640 MiB workspace.
        build_scr = max(
            (640 << 20) if use_f32_x else (192 << 20),
            int(2.4 * 8 * (ncart * ncart + rcol_x // 8) * max_aux_ncart) + (256 << 20),
        )
        k_scr = u_bytes + min(256 << 20, 16 * n * pblk_x * occ) + (256 << 20 if use_f32_x else (128 << 20))
        if for_response:
            # AO-pair-blocked GIAO stream caps GIAO scratch <= 384 MiB for any l_max / nao.
            # giao_jk holds cached by_ (cubic) + bcp (cubic) alongside scratch; giao_k_mat streams host-buffered BM'.
            giao_shell_scr_x = 448 << 20
            resp_scr = max(2 * cubic + u_bytes + (192 << 20), 2 * cubic + giao_shell_scr_x)
        else:
            resp_scr = 0
        stage_x = 2 * rcol_x * pblk_x
        if self.exchange_residual_tol is not None:
            # Primary plus worst-case residual, two London maps, LR eigensystem,
            # two SPD chart solves, Gram eigenvectors and a streamed rotation panel.
            pair_bytes = 2 * rcol_x * aux + row_map_x
            maps = 8 * (5 * aux**2 + 2 * aux)
            setup = max(build_scr, 8 * (10 * aux**2 + rcol_x // 8) + (128 << 20))
            work = maps + max(setup, k_scr + 2 * by_bytes, resp_scr + 2 * cubic) + (64 << 20)
            return pair_bytes + work, pair_bytes, work, 0, unpack_x_mb
        if self.srx_fit_mode == "common":
            # The exchange handle borrows J's immutable columns and pair map.
            work = w_bytes + by_bytes + max(k_scr, resp_scr) + 16 * n * n + (64 << 20)
            return work, 0, work, 0, unpack_x_mb
        work_x = w_bytes + by_bytes + max(build_scr, k_scr, resp_scr) + 16 * n * n + (64 << 20)
        b_gpu_x = ((rcol_x // 2) * naux_eff_x + row_map_x + stage_x + 3 * rcol_x) if use_f32_x else b_eff_x
        return b_gpu_x + work_x, b_eff_x, work_x, stage_x, unpack_x_mb

    def _build_fit_j(self, *, for_response: bool = False) -> None:
        """Build right-sized Coulomb DensityFit `fit_j` via the unified J/X/grid/RI/tiled-RI/THC planner."""

        if self.fit_j is not None:
            if self._v10:
                self._release_fit_x(drain_pool=False)
            try:
                self.fit_j.close()
            except Exception:
                pass
            self.fit_j = None
            self._fit_j_arena_bytes = 0
            self._fit_j_response_ready = False

        self._prepare_planner_cache()
        # A transient GTO device returns its arena on close. Keep its idle handles
        # only if the unmodified plan fits in currently free memory, including X.
        if (for_response and not self.unrestricted and self.mr_mode == "log_rpa"
                and self.lr_compress == 0 and self.exchange_residual_tol is None
                and self.auxmol_j is self.auxmol_x and not self._split_srx
                and self.solvent is None and self.embedding is None
                and not any(k in os.environ for k in (
                    "LOUPDFT_DEVICE_POOL", "LOUPDFT_GTO_GPUS", "LOUPDFT_GTO_HOST_B",
                    "LOUPDFT_GTO_HOST_WORK", "LOUPDFT_GTO_B_DEVICE_GIB", "LOUPDFT_GTO_DIRECT",
                    "LOUPDFT_GTO_UNPACK_MB", "LOUPDFT_GTO_STAGE", "LOUPDFT_GTO_STORE_B_F32",
                    "LOUPDFT_GTO_AOCACHE_GIB", "LOUPDFT_GTO_AOCACHE", "LOUPDFT_GTO_B32CACHE",
                    "LOUPDFT_V7_RI_TILED", "LOUPDFT_V7_DECOUPLE_CORR_ARENA"))
                and self._allocate_fit_j(for_response=True, resident_only=True)):
            return

        # Reclaim uncollected handles and pooled devices *before* selecting a
        # capped, host-spilled or alternate correlation plan under pressure.
        import gc
        from ._lib import release_cached_devices

        gc.collect()
        release_cached_devices()
        self._allocate_fit_j(for_response=for_response, resident_only=False)

    def _allocate_fit_j(self, *, for_response: bool, resident_only: bool) -> bool:
        """Return False before any allocation if the resident-only plan lacks headroom."""
        from .gto import _dense_plan_single, _dense_plan_with_unpack, _host_available_bytes

        n = int(self.mol.nao)
        aux_j = int(self.auxmol_j.nao)
        occ = max(1, max(self.mol.nelec) if self.unrestricted else self.mol.nelectron // 2)
        col = 4 * n * (n + 1)
        rcol_j = 8 * int(self._np_res_j) if self._np_res_j is not None else col
        row_map_j = (4 * (n * (n + 1) // 2) + 4 * (rcol_j // 8) + 4096) if rcol_j < col else 0

        free_b, total_b, room_b = _gpu_room_bytes(-1)

        user_unpack = os.environ.get("LOUPDFT_GTO_UNPACK_MB")
        if user_unpack:
            unpack_j_mb = int(float(user_unpack))
        else:
            unpack_j_mb = 256
        self._unpack_j_mb = max(16, unpack_j_mb)
        grid_gib_j = 0.25 if n <= 120 else 0.35

        env_j: dict[str, str] = {}
        if not user_unpack:
            env_j["LOUPDFT_GTO_UNPACK_MB"] = str(self._unpack_j_mb)

        host_avail = _host_available_bytes()
        host_base = 80 * aux_j * aux_j + 320 * n * n
        host_room = None if host_avail is None else int(0.8 * host_avail) - host_base
        grid_b = int(grid_gib_j * _GIB)

        # Compute exact fit_j workspace across build, SCF, post-SCF (RI / tiled RI / Theta-only THC), and response.
        u_cap = self._unpack_j_mb << 20
        pblk_j = max(1, min(aux_j, u_cap // max(1, 8 * n * n)))
        u_bytes = min(u_cap, 8 * aux_j * n * n)
        w_bytes = 8 * aux_j * aux_j
        stage_j = 2 * rcol_j * pblk_j
        ncart = int(self.mol.nao_cart())
        max_aux_l = max((int(self.auxmol_j.bas_angular(s)) for s in range(self.auxmol_j.nbas)), default=0)
        max_aux_ncart = (max_aux_l + 1) * (max_aux_l + 2) // 2
        # Uncompressed fit_j passes workspace=0 to cartesian_blocks (only x = ncart^2*cmax*8 + metric/fit_W).
        build_scr_j = 24 * aux_j * aux_j + max(
            256 << 20, 2 * 8 * ncart * ncart * max_aux_ncart + (192 << 20)
        )
        scf_scr_j = u_bytes + min(256 << 20, 16 * n * pblk_j * occ) + grid_b + (512 << 20)

        elem_b = 4 if self.ozaki_slices == -1 else 8
        spin_mult = 2 if self.unrestricted else 1
        if self._dyson_pts_val is not None:
            n_dyson_pts = int(self._dyson_pts_val.shape[0])
        else:
            pts_per_atom = {0: 2400, 1: 3600, 2: 6800, 3: 12000, 4: 20000}.get(int(self.dyson_grid_level), 12000)
            n_dyson_pts = pts_per_atom * int(self.mol.natm)
        ne2_b = 8 * aux_j * aux_j
        pgg_scr = (
            min(1600 << 20, int(0.55 * n_dyson_pts) * aux_j * elem_b + (192 << 20)) + 4 * ne2_b
            if self.fxc_mode != -1
            else 0
        )
        nocc_act = max(1, occ - (num_core_orbitals(self.mol) if self.frozen_core else 0))
        nvirt_act = max(1, n - occ)
        bia_est = aux_j * nocc_act * nvirt_act * elem_b * spin_mult

        # Match gto_dyson_rpa.cu exact per-frequency footprint (5.0 ne2 FP32 RKS, 12 ne2 FP64 RKS).
        dyson_per_w = int((5.0 if elem_b == 4 else 12.0) * ne2_b * (2.9 if self.unrestricted else 1.0))
        bm_target = min(self.nomega, (8 if ne2_b <= (64 << 20) else 4) if elem_b == 4 else (4 if ne2_b <= (64 << 20) else 2))
        dyson_opt = 8 * ne2_b + bm_target * dyson_per_w + (192 << 20)
        dyson_min = 8 * ne2_b + min(self.nomega, 2) * dyson_per_w + (192 << 20)
        # Tiled RI: no persistent B_{P,ia}; needs panel (~256-384 MiB) + Dyson batch OR 28 FP32 MR-OS matrices.
        mros_tiled_opt = (14 * ne2_b if elem_b == 4 else 8 * ne2_b) + (384 << 20)
        ri_incore_scr = max(pgg_scr, bia_est + dyson_opt)
        ri_tiled_opt = max(pgg_scr, dyson_opt, mros_tiled_opt)
        ri_tiled_min = max(pgg_scr, dyson_min, (6 * ne2_b) + (320 << 20))

        # Theta-only THC arena peak: d_s (8m^2) + fallback d_y (8*ne*m) + 384 MiB OR in-place Green/MR-OS (4*elem_b*m^2).
        nmu_thc = int(max(10.5 * n, 85.0 * int(self.mol.natm)))
        thc_build_scr = 8 * nmu_thc * nmu_thc + 8 * aux_j * nmu_thc + (384 << 20)
        thc_mros_mult = 6 if self.unrestricted else 4
        thc_corr_scr = max(
            thc_mros_mult * elem_b * nmu_thc * nmu_thc + 2 * elem_b * aux_j * nmu_thc + 6 * ne2_b,
            dyson_opt,
        ) + (256 << 20)
        thc_scr_j = max(pgg_scr, thc_build_scr, thc_corr_scr)

        # Unified J + X reservation: know fit_x's exact screened compressed footprint upfront!
        resident_x_est, _, _, _, _ = self._estimate_fit_x_resident_bytes(room_b)
        reserve_for_x = (
            min(resident_x_est, max(1024 << 20, int(0.38 * room_b)))
            if room_b > 0
            else resident_x_est
        )
        b_j_est = rcol_j * aux_j + row_map_j
        tiled_env = os.environ.get("LOUPDFT_V7_RI_TILED", "auto").strip().lower() or "auto"
        # Soft ceiling keeps C48 <= 14 GiB on 20 GiB cards while allowing full room on smaller cards.
        soft_cap = (
            min(room_b, max(room_b - (2560 << 20), int(0.76 * total_b)))
            if (total_b >= (18 << 30) and not for_response)
            else room_b
        )

        if self.use_thc == "on":
            corr_scr_j = thc_scr_j
        elif tiled_env in ("1", "on", "true", "yes"):
            corr_scr_j = ri_tiled_opt if (room_b <= 0 or b_j_est + w_bytes + ri_tiled_opt + reserve_for_x <= room_b) else ri_tiled_min
        elif tiled_env in ("0", "off", "false", "no"):
            corr_scr_j = ri_incore_scr
        else:
            # Prefer in-core RI if it fits cleanly within soft_cap alongside fit_x; otherwise choose tiled RI
            # middle tier before ever spilling B_j to host or falling back to Theta-only THC.
            if room_b <= 0 or (b_j_est + w_bytes + ri_incore_scr + reserve_for_x <= soft_cap):
                corr_scr_j = ri_incore_scr
            elif b_j_est + w_bytes + ri_tiled_opt + reserve_for_x <= room_b:
                corr_scr_j = ri_tiled_opt
            elif b_j_est + w_bytes + ri_tiled_min + reserve_for_x <= room_b:
                corr_scr_j = ri_tiled_min
            else:
                corr_scr_j = thc_scr_j if self.use_thc != "off" else ri_tiled_min

        # Exact NMR/grad response headroom whenever uncompressed (lr_compress==0), small/medium (n<=320), or requested.
        cubic_j = 8 * n * aux_j * occ
        want_resp = bool(for_response) or (self.lr_compress == 0.0) or (n <= 320)
        if want_resp:
            nbuf_b = aux_j * nocc_act * nvirt_act * 8
            # AO-pair-blocked GIAO stream caps GIAO scratch <= 384 MiB (+ Ozaki margin = 512 MiB) for any l_max / nao.
            giao_shell_scr_j = 512 << 20
            giao_peak_b = max(2 * cubic_j + u_bytes + (256 << 20), giao_shell_scr_j)
            nmr_thc_auto = int(os.environ.get("LOUPDFT_NMR_THC_AUTO_NAO", "380") or "380")
            use_thc_resp = (self.use_thc == "on") or (self.use_thc == "auto" and n >= nmr_thc_auto)
            if resident_only and use_thc_resp:
                return False
            if use_thc_resp:
                # Theta-only build_mag Theorem-3 level=3 THC NMR avoids 16*nbuf dense B0/B1/gam0/gam1 storage.
                # Actual level=3 nmu is ~9.5-10.2*nao (e.g. 5118 for nao=505 Cr(CO)6); Part A & Part B do not overlap.
                corr_scr_j = thc_scr_j
                nmu_nmr = int(max(10.3 * n, 115.0 * int(self.mol.natm)))
                if self.mr_mode == "diff":
                    nmr_peak_b = max(thc_scr_j, 12 * 8 * nmu_nmr * nmu_nmr + 14 * ne2_b + (768 << 20))
                else:
                    nmr_peak_b = max(thc_scr_j, 8 * 8 * nmu_nmr * nmu_nmr + 4 * ne2_b + (768 << 20))
            else:
                # Streamed v8 v7_nmr_response_rks runs Part A (8+8=16*nbuf + 18-20*ne2) and Part B (8+7=15*nbuf +
                # 14*ne2 for diff; 0 for log_rpa/ring/ring_diff) in disjoint ArenaScopes + Ozaki-I scratch headroom.
                part_a_ne2 = 22 if self.mr_mode in ("ring_diff", "log_rpa") else 18
                part_a_b = 16 * nbuf_b + part_a_ne2 * ne2_b
                part_b_b = (15 * nbuf_b + 14 * ne2_b) if self.mr_mode == "diff" else 0
                nmr_peak_b = max(part_a_b, part_b_b) + (384 << 20)
            # The closed-shell response functions take an arena of their own from free memory when this one is too
            # small (PostScfArenaGuard): reserving their peak here as well would only take that memory away.
            if self.mol.spin == 0 and os.environ.get("LOUPDFT_V7_DECOUPLE_CORR_ARENA", "1") != "0":
                if resident_only and nmr_peak_b > 4 << 30:
                    return False
                nmr_peak_b = min(nmr_peak_b, 4 << 30)
            resp_raw = max(giao_peak_b, nmr_peak_b)
            if room_b > 0:
                resp_cap = max(giao_peak_b, int(0.80 * room_b) - b_j_est - w_bytes - (256 << 20))
                resp_scr_j = min(resp_raw, resp_cap)
            else:
                resp_scr_j = resp_raw
        else:
            resp_scr_j = 0
        # Reserve persistent by_ = B_j @ Co whenever NMR/grad response will call fit_j.set_k_right(Co)
        # (a_sr != 0) or SCF keeps in-core B_j @ Co, so correlated response never loses Ozaki-I scratch room.
        inc_by_j = (
            cubic_j
            if (
                (want_resp and self.a_sr != 0.0)
                or (self.single_switch is not None and self.single_switch > 0.0 and cubic_j <= (256 << 20))
            )
            else 0
        )
        # Decouple post-SCF correlation scratch from fit_j's permanent SCF arena on large non-response
        # energy runs: PostScfArenaGuard in gto_dyson_rpa.cu allocates a temporary correlation Arena out
        # of VRAM reclaimed by _release_fit_x(), slashing simultaneous SCF peak VRAM by 3-4 GiB!
        decouple_corr = (
            (not want_resp)
            and (self.use_thc != "on")
            and (b_j_est >= (256 << 20))
            and (os.environ.get("LOUPDFT_V7_DECOUPLE_CORR_ARENA", "1") != "0")
        )
        eff_corr_scr_j = 0 if decouple_corr else corr_scr_j
        work_j_tight = w_bytes + inc_by_j + max(build_scr_j, scf_scr_j, eff_corr_scr_j, resp_scr_j) + (64 << 20)

        ao_limit_gib = 0.5
        if resident_only:
            if (not room_b or host_room is None or host_room < 0
                    or corr_scr_j != ri_incore_scr or resp_scr_j < resp_raw):
                return False
            # Explicit arena sizes and DensityFit's independent placement checks
            # must both allow the full uncompressed, device-resident pair.
            x_bytes, _, _, _, x_mb = self._estimate_fit_x_resident_bytes(room_b, for_response=True)
            def dense_bytes(grid, unpack):
                return _dense_plan_single(n, aux_j, occ, room_b, host_room, "0", "0", "0", None,
                                          grid, unpack, res_col=rcol_j).arena

            j_need = max(b_j_est + work_j_tight, dense_bytes(grid_b, u_cap))
            x_need = max(x_bytes, dense_bytes(0, x_mb << 20))
            # Reserve both external FP32 exchange caches, then let the
            # shared-window plan keep more immutable AO panels, still
            # inside the same 80% response ceiling after the device reserve.
            slack = int(0.80 * room_b) - j_need - x_need - 8 * n * n * aux_j
            if slack < 512 << 20:
                return False
            if self._v10:
                ao_limit_gib = max(0.5, min(2.0, slack / (4 * _GIB)))

        with _scoped_env(env_j):
            mode = os.environ.get("LOUPDFT_GTO_HOST_B", "auto").strip().lower() or "auto"
            hw_env = os.environ.get("LOUPDFT_GTO_HOST_WORK", "auto").strip().lower() or "auto"
            cap_env = os.environ.get("LOUPDFT_GTO_B_DEVICE_GIB")
            cap_b = int(float(cap_env) * _GIB) if cap_env else None
            plan_j, _ = _dense_plan_with_unpack(
                n, aux_j, occ, room_b, host_room, mode, hw_env, "0", cap_b, grid_b,
                res_col=rcol_j, need_cubic=want_resp, shrink_unpack=True, aux_raw=aux_j, unpack_cap=u_cap,
            )

            # If B_j is split to host and THC is allowed (and not decoupled), ensure Theta-only THC scratch fits.
            if int(plan_j.cols) < aux_j and self.use_thc != "off" and not decouple_corr:
                work_j_tight = max(work_j_tight, w_bytes + inc_by_j + thc_scr_j + (64 << 20))

            arena_j = row_map_j + rcol_j * int(plan_j.cols) + work_j_tight + (stage_j if int(plan_j.cols) < aux_j else 0)
            if cap_env is None and mode == "auto" and room_b > 0:
                if arena_j > max(0, room_b - reserve_for_x):
                    b_cap_j = max(512 << 20, room_b - work_j_tight - stage_j - reserve_for_x - row_map_j)
                    env_j["LOUPDFT_GTO_B_DEVICE_GIB"] = f"{b_cap_j / _GIB:.6f}"
                    plan_j, _ = _dense_plan_with_unpack(
                        n, aux_j, occ, room_b, host_room, mode, hw_env, "0", int(b_cap_j), grid_b,
                        res_col=rcol_j, need_cubic=want_resp, shrink_unpack=True, aux_raw=aux_j, unpack_cap=u_cap,
                    )
                    arena_j = (
                        row_map_j
                        + rcol_j * int(plan_j.cols)
                        + work_j_tight
                        + (stage_j if int(plan_j.cols) < aux_j else 0)
                    )

        if free_b > 0:
            arena_j = min(arena_j, max(work_j_tight + stage_j, int(0.92 * free_b)))
        arena_gib_j = max(0.25, arena_j / _GIB)

        with _scoped_env(env_j):
            self.fit_j = DensityFit(
                self._integral_mol,
                self.auxmol_j,
                arena_gib=arena_gib_j,
                fit_method="dense",
                omega=0.0,
                grid_gib=grid_gib_j,
                _require_stored=True,
                _need_cubic=want_resp,
                _unpack_mb=self._unpack_j_mb,
                _np_res=self._np_res_j,
                _window=(self.a_sr, self.delta_srx, self.omega_x, self.omega_f)
                        if (self.srx_fit_mode == "common" and self._window_pre is None) else None,
                _window_pre=self._window_pre if self.srx_fit_mode == "common" else None,
                _nmr_fast_opts=self._nmr_fast_opts,
            )
        self._fit_j_arena_bytes = int(arena_gib_j * _GIB)
        self._fit_j_response_ready = want_resp
        self._fit_j_corr_decoupled = bool(decouple_corr)
        self._ao_limit_gib = ao_limit_gib
        self._on_grid = None
        return True

    def _build_fit_x(self, *, for_response: bool = False) -> None:
        """Build right-sized long-range exchange DensityFit `fit_x` reusing cached W_x and screened pairs."""
        self._release_fit_x(drain_pool=True)
        self._prepare_planner_cache()
        common = self.srx_fit_mode == "common"

        n = int(self.mol.nao)
        aux = int(self.auxmol_x.nao)
        naux_eff_x = int(self._naux_eff_x or aux)
        occ = max(1, max(self.mol.nelec) if self.unrestricted else self.mol.nelectron // 2)
        col = 4 * n * (n + 1)
        rcol_x = 8 * int(self._np_res_x) if self._np_res_x is not None else col
        row_map_x = (4 * (n * (n + 1) // 2) + 4 * (rcol_x // 8) + 4096) if rcol_x < col else 0

        # Small uncompressed systems have negligible cubic memory (< 15 MiB): build response-ready directly.
        use_response = bool(for_response) or (n <= 150 and self.lr_compress == 0.0)
        user_unpack = os.environ.get("LOUPDFT_GTO_UNPACK_MB")
        free_b, _, room_b = _gpu_room_bytes(-1)

        resident_x, b_eff, work_x, stage_bytes, unpack_x_mb = self._estimate_fit_x_resident_bytes(
            max(room_b, free_b), for_response=use_response
        )
        self._unpack_x_mb = unpack_x_mb
        u_cap = self._unpack_x_mb << 20
        pblk_x = max(1, min(naux_eff_x, u_cap // max(1, 8 * n * n)))

        env_x: dict[str, str] = {}
        if not user_unpack:
            env_x["LOUPDFT_GTO_UNPACK_MB"] = str(self._unpack_x_mb)

        from .gto import _dense_plan_with_unpack, _host_available_bytes

        user_b_ctrl = (os.environ.get("LOUPDFT_GTO_B_DEVICE_GIB") is not None) or (
            os.environ.get("LOUPDFT_GTO_HOST_B") is not None
        )
        use_f32_x = self._want_fit_x_f32(naux_eff_x, aux, b_eff, for_response=use_response)
        fits_resident = (free_b <= 0) or (resident_x <= min(int(0.88 * free_b), room_b + (512 << 20)))

        if self._v10 or self.exchange_residual_tol is not None:
            if not fits_resident or not self.fit_j._in_core_df:
                raise MemoryError("combined exchange requires resident J and K fits; no host spill or split fallback")
            arena_x = resident_x
        elif fits_resident and not user_b_ctrl:
            env_x["LOUPDFT_GTO_HOST_B"] = "0"
            if use_f32_x:
                env_x["LOUPDFT_GTO_STORE_B_F32"] = "1"
            arena_x = resident_x
        else:
            if room_b > 0 and (b_eff + work_x + stage_bytes > int(0.88 * room_b)) and not user_b_ctrl:
                avail_b = max(0, int(0.88 * room_b) - work_x - stage_bytes - row_map_x)
                cap_cols = (avail_b // max(1, rcol_x * pblk_x)) * pblk_x
                cap_bytes = cap_cols * rcol_x
                env_x["LOUPDFT_GTO_B_DEVICE_GIB"] = f"{cap_bytes / _GIB:.6f}"
            with _scoped_env(env_x):
                mode_x = os.environ.get("LOUPDFT_GTO_HOST_B", "auto").strip().lower() or "auto"
                hw_x = os.environ.get("LOUPDFT_GTO_HOST_WORK", "auto").strip().lower() or "auto"
                cap_env_x = os.environ.get("LOUPDFT_GTO_B_DEVICE_GIB")
                cap_bx = int(float(cap_env_x) * _GIB) if cap_env_x else None
                host_avail = _host_available_bytes()
                host_room = None if host_avail is None else int(0.8 * host_avail) - (80 * aux * aux + 320 * n * n)
                plan_x, _ = _dense_plan_with_unpack(
                    n, naux_eff_x, occ, room_b, host_room, mode_x, hw_x, "0", cap_bx, 0,
                    res_col=rcol_x, need_cubic=False, shrink_unpack=True, aux_raw=aux,
                    skip_metric=(self._wfit_x_cache is not None), unpack_cap=u_cap,
                )

            b_dev_cols = min(int(plan_x.cols), naux_eff_x)
            arena_x = row_map_x + rcol_x * b_dev_cols + work_x + (stage_bytes if b_dev_cols < naux_eff_x else 0)
            if free_b > 0:
                arena_x = min(arena_x, max(work_x + stage_bytes, int(0.92 * free_b)))
        arena_gib_x = max(0.125, arena_x / _GIB)

        with _scoped_env(env_x):
            self.fit_x = DensityFit(
                self._integral_mol,
                self.auxmol_x,
                arena_gib=arena_gib_x,
                fit_method="dense",
                omega=0. if common else self.omega_x,
                grid_gib=0.0,
                compress=self.lr_compress if self.exchange_residual_tol is None else 0.0,
                _exchange=None if self.exchange_residual_tol is None else (
                    self.fit_j, self.a_sr, self.exchange_residual_tol, max(self.lr_compress, 1e-9)),
                _require_stored=True,
                _need_cubic=bool(use_response),
                _unpack_mb=self._unpack_x_mb,
                _wfit_pre=self._wfit_x_cache,
                _np_res=self._np_res_x,
                _window_j=self.fit_j if common else None,
                _nmr_fast_opts=self._nmr_fast_opts,
            )
        self.exchange_stats = self.fit_x.exchange_stats
        if self.exchange_stats is not None:
            arena = self.fit_x.arena_stats()
            self.exchange_stats.update(setup_high_water_bytes=arena["high_water"],
                                       resident_bytes=arena["used"], arena_bytes=arena["capacity"])
        self._fit_x_arena_bytes = int(arena_gib_x * _GIB)
        self._fit_x_response_ready = bool(use_response)

    def _ensure_fit_x(self, *, for_response: bool = True) -> None:
        """Lazily (re)build `fit_x` (and ensure response headroom on `fit_j` when needed for grad/NMR)."""
        m_x_pre = None
        if self.auxmol_x is None:
            if self.auxmol_j is None:
                self.auxmol_j = self._make_fit_auxmol()
            if self.lr_compress > 0.0 and self.exchange_residual_tol is None:
                self.auxmol_x, m_x_pre = prune_auxmol_lr(
                    self.auxmol_j, self.omega_x, thr=self.lr_compress, return_metric=True
                )
            else:
                self.auxmol_x = self.auxmol_j
        self._prepare_planner_cache(m_x_pre=m_x_pre)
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

    def _one_electron(self, mol):
        t0 = time.perf_counter()
        self._ovlp = np.asarray(mol.intor("int1e_ovlp"), dtype=np.float64)
        self._hcore = np.asarray(mol.intor("int1e_kin") + mol.intor("int1e_nuc"), dtype=np.float64)
        if mol.has_ecp():
            self._hcore = self._hcore + np.asarray(mol.intor("ECPscalar"), dtype=np.float64)
        self.s = self._ovlp
        self.h = self._hcore
        self._orth_inv = None
        if mol.nao < 500:
            import scipy.linalg

            try:
                lo = scipy.linalg.cholesky(self._ovlp, lower=True)
                if float(np.min(np.diag(lo))) > 1e-4:
                    self._orth_inv = np.ascontiguousarray(
                        scipy.linalg.solve_triangular(lo, np.eye(mol.nao, dtype=np.float64), lower=True)
                    )
            except np.linalg.LinAlgError:
                self._orth_inv = None
        self._enuc = float(mol.energy_nuc())
        self._build_timings["t_1e"] = time.perf_counter() - t0

    def build(self):
        if not self._v10:
            return self._build()
        self._validate_v10()
        try:
            return self._build()
        except BaseException:
            # Do not let a partial J/K allocation look like a reusable build.
            self.close()
            raise

    def _build(self):
        t0 = time.perf_counter()
        self.close()
        self._build_timings = {}

        t_a0 = time.perf_counter()
        if self._v10:
            # London orbitals (Wolinski, Hinton & Pulay, JACS 112, 8251, 1990).
            # A common translation is a gauge choice, not a rotation. Choose it
            # before building *any* operators to avoid multiplying stationarity
            # errors by an arbitrary lab origin. Never move the caller's Mole.
            from copy import deepcopy
            from pyscf.gto.mole import PTR_ENV_START

            self._input_mol = self.mol
            self._grid_spec = deepcopy(self._v10_grid_spec())
            self._input_data = self.mol._env[PTR_ENV_START:].copy()
            xyz = self.mol.atom_coords()
            self._giao_origin = xyz.mean(axis=0)
            self._centred_mol = self.mol.copy()
            self._centred_mol.unit = "Bohr"
            self._centred_mol.symmetry = False
            self._centred_mol.set_geom_(xyz - self._giao_origin)
        mol = self._integral_mol
        auxmol = self._make_fit_auxmol()
        self.auxmol_j = auxmol
        if self.lr_compress > 0.0 and self.exchange_residual_tol is None:
            auxmol_x, m_x_pre = prune_auxmol_lr(auxmol, self.omega_x, thr=self.lr_compress, return_metric=True)
        else:
            auxmol_x, m_x_pre = auxmol, None
        self.auxmol_x = auxmol_x
        self._build_timings["t_auxmol"] = time.perf_counter() - t_a0

        self._prepare_planner_cache(m_x_pre=m_x_pre)

        overlap_grids = (self._v10 or mol.natm >= 8) and os.environ.get("LOUPDFT_V7_OVERLAP_GRIDS", "1") != "0"
        overlap_core = overlap_grids and self._v10
        core: concurrent.futures.Future[None] | None = None
        if not overlap_core:
            self._one_electron(mol)

        want_coarse = (
            self.coarse_grid_level is not None
            and self.coarse_grid_level < self.grid_level
            and self.single_switch is not None
            and self.mol.nelectron > 1
        )
        defer_fine_grids = overlap_grids and want_coarse and int(self.mol.natm) >= 12

        def _pack_dyson_pts(dyson_g):
            pts = np.empty((dyson_g.weights.size, 4), dtype=np.float64)
            pts[:, :3] = dyson_g.coords
            pts[:, 3] = dyson_g.weights
            return np.ascontiguousarray(pts, dtype=np.float64)

        coarse_fut: concurrent.futures.Future | None = None
        scf_fut: concurrent.futures.Future | None = None
        dyson_fut: concurrent.futures.Future | None = None
        grid_ex: concurrent.futures.ThreadPoolExecutor | None = None
        self._grid_t0 = time.perf_counter()

        def _make_grid(m, lvl):
            if self._grid_builder is not None and lvl == int(self.grid_level):
                return self._grid_builder(m)
            return _build_pyscf_grids(m, lvl)

        if self._shared_grids is not None or self._gpu_grid_builder is not None:
            if overlap_core:
                grid_ex = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="tenxc_v7_grid")
                self._grid_executor = grid_ex
                core = grid_ex.submit(self._one_electron, mol.copy())
            if self._shared_grids is not None:
                self._scf_grids_val = self._shared_grids
                self._coarse_grids = None
                self._dyson_grids_val = self._shared_grids
                self._dyson_pts_val = _pack_dyson_pts(self._shared_grids)
                self._build_timings["t_grids"] = 0.0
                self._build_timings["t_grids_cpu"] = 0.0
            overlap_grids = False
        elif overlap_grids:
            # Order coarse -> scf -> dyson sequentially on a single background worker thread so
            # PySCF's OpenMP grid builder never oversubscribes cores against a second grid thread
            # or fit_j/fit_x/init_guess_by_minao (eliminates 2x52-thread contention during build/SCF).
            need_levels: list[int] = []
            if want_coarse:
                need_levels.append(int(self.coarse_grid_level))
            if int(self.grid_level) not in need_levels:
                need_levels.append(int(self.grid_level))
            if int(self.dyson_grid_level) not in need_levels:
                need_levels.append(int(self.dyson_grid_level))
            grid_ex = concurrent.futures.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="tenxc_v7_grid"
            )
            # The common Coulomb fit needs neither h nor S. Compute them
            # from a private molecule while assembling the device columns.
            if overlap_core:
                self._grid_executor = grid_ex
                core = grid_ex.submit(self._one_electron, mol.copy())
            futs = {lvl: grid_ex.submit(_make_grid, mol, lvl) for lvl in need_levels}
            scf_fut = futs[int(self.grid_level)]
            coarse_fut = futs[int(self.coarse_grid_level)] if want_coarse else None
            dyson_fut = futs[int(self.dyson_grid_level)]
        else:
            tg0 = time.perf_counter()
            scf_g = _make_grid(mol, self.grid_level)
            coarse_g = (
                _build_pyscf_grids(mol, self.coarse_grid_level)
                if (want_coarse and scf_g.weights.size >= 40000)
                else None
            )
            if self.dyson_grid_level == self.grid_level:
                dyson_g = scf_g
            elif coarse_g is not None and self.dyson_grid_level == self.coarse_grid_level:
                dyson_g = coarse_g
            else:
                dyson_g = _build_pyscf_grids(mol, self.dyson_grid_level)
            self._scf_grids_val = scf_g
            self._coarse_grids = coarse_g
            self._dyson_grids_val = dyson_g
            self._dyson_pts_val = _pack_dyson_pts(dyson_g)
            dt_g = time.perf_counter() - tg0
            self._build_timings["t_grids"] = dt_g
            self._build_timings["t_grids_cpu"] = dt_g

        try:
            t_fj0 = time.perf_counter()
            self._build_fit_j(for_response=self.for_response)
            self._build_timings["t_fit_j"] = time.perf_counter() - t_fj0
            if self.solvent is not None:
                self.solvent.bind(self)
            if self.embedding is not None:
                self.embedding.bind(self)

            t_fx0 = time.perf_counter()
            self._build_fit_x(for_response=self.for_response)
            self._build_timings["t_fit_x"] = time.perf_counter() - t_fx0
            if core is not None:
                core.result()

            if self._split_srx:
                t_fxf0 = time.perf_counter()
                self._build_fit_xf(for_response=self.for_response)
                self._build_timings["t_fit_xf"] = time.perf_counter() - t_fxf0
        except BaseException:
            if grid_ex is not None:
                grid_ex.shutdown(wait=True)
            raise

        if not overlap_grids and grid_ex is not None:
            grid_ex.shutdown(wait=False)
            self._grid_executor = None
        if overlap_grids and grid_ex is not None:
            t_gw0 = time.perf_counter()
            if defer_fine_grids and coarse_fut is not None:
                # Join ONLY fast level-0 coarse grid now; let level-3 SCF & level-1 Dyson grids keep
                # building concurrently on CPU while coarse SCF executes on GPU!
                self._coarse_grids = coarse_fut.result()
                self._grid_executor = grid_ex
                self._scf_grid_fut = scf_fut
                self._dyson_grid_fut = dyson_fut
                self._build_timings["t_grids"] = time.perf_counter() - t_gw0
            else:
                scf_g = scf_fut.result()
                coarse_g = (
                    coarse_fut.result()
                    if (coarse_fut is not None and scf_g.weights.size >= 40000)
                    else None
                )
                dyson_g = dyson_fut.result()
                grid_ex.shutdown(wait=False)
                self._grid_executor = None
                self._scf_grids_val = scf_g
                self._coarse_grids = coarse_g
                self._dyson_grids_val = dyson_g
                self._dyson_pts_val = _pack_dyson_pts(dyson_g)
                self._build_timings["t_grids"] = time.perf_counter() - t_gw0
                self._build_timings["t_grids_cpu"] = time.perf_counter() - self._grid_t0

        if self._gpu_grid_builder is not None and self._shared_grids is None:
            tg0 = time.perf_counter()
            scf_g = self._gpu_grid_builder(mol, self.fit_j)
            self._scf_grids_val = scf_g
            self._coarse_grids = None
            self._dyson_grids_val = scf_g
            self._dyson_pts_val = _pack_dyson_pts(scf_g)
            dt_g = time.perf_counter() - tg0
            self._build_timings["t_grids"] = dt_g
            self._build_timings["t_grids_cpu"] = dt_g

        t_sg0 = time.perf_counter()
        self._on_grid = None
        self._use_grid(self._coarse_grids if self._coarse_grids is not None else self._scf_grids)
        self._build_timings["t_set_grid"] = time.perf_counter() - t_sg0
        self._t_build = time.perf_counter() - t0
        return self

    def _eigh(self, f: np.ndarray, nocc: int | None = None):
        """Orbital energies and coefficients; ``nocc`` permits returning only that many lowest pairs."""
        f_sym = 0.5 * (f + f.T)
        if self.mol.nao >= 500 and os.environ.get("LOUPDFT_GTO_GPU_EIGH", "1") != "0":
            e, c = self.fit_j.eigh(f_sym, self._ovlp)
            return np.asarray(e, dtype=np.float64), np.asarray(c, dtype=np.float64)
        from scipy.linalg import eigh

        if self._orth_inv is not None:
            f_orth = self._orth_inv @ f_sym @ self._orth_inv.T
            part = {} if nocc is None else dict(subset_by_index=[0, nocc - 1], driver="evr")
            e, u = eigh(0.5 * (f_orth + f_orth.T), **part)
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

    def _k_midpoint_delta(self, fit: DensityFit, cr: np.ndarray, d: np.ndarray, kref: np.ndarray) -> np.ndarray:
        """Exact 1-pass midpoint incremental exchange: K[(cr+d)(cr+d)^T] = kref + M + M^T, M = K[d (cr + 0.5 d)^T].

        Screens negligible columns of d (< 1e-7 * max_col_norm or < 1e-12 abs) before calling get_k_factors.
        """
        norms = np.linalg.norm(d, axis=0)
        max_n = float(norms.max()) if norms.size else 0.0
        if max_n <= 1.0e-12:
            return kref
        thr = max(1.0e-12, 1.0e-7 * max_n)
        mask = norms >= thr
        if not np.any(mask):
            return kref
        d_act = d[:, mask]
        mid_act = cr[:, mask] + 0.5 * d_act
        m = self._get_k_factors_chunked(fit, d_act, mid_act)
        return kref + m + m.T

    def _k_rks_of(self, fit: DensityFit, co: np.ndarray, which: str) -> np.ndarray:
        """Exact exchange K[co co^T] with 1-pass midpoint incremental FP32 updates and periodic FP64 refresh."""
        if getattr(fit, "direct", False):
            # Direct mode runs 1 symmetric integral pass in FP64 (half the cost of 2-pass incremental).
            return self._get_k_factors_chunked(fit, co)
        pending_attr = f"_kref_{which}_pending"
        ref_attr = f"_kref_{which}"
        age_attr = f"_kref_{which}_age"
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
            setattr(self, age_attr, 0)
            return k
        ref = getattr(self, ref_attr)
        if ref is None or co.shape != ref[0].shape:
            return self._get_k_factors_chunked(fit, co)
        cr, kref, use_right = ref
        w, _, vt = np.linalg.svd(co.T @ self._ovlp @ cr)
        d = co @ (w @ vt) - cr
        age = int(getattr(self, age_attr)) + 1
        max_step = float(np.max(np.abs(d))) if d.size else 0.0
        # Periodic exact FP64 reference refresh (every 6 incremental cycles or on a large density jump).
        if age >= 6 or max_step > 0.25:
            fit.set_k_single(False)
            if use_right:
                fit.set_k_right(co)
                k = fit.get_k_right([co])[0]
            else:
                k = self._get_k_factors_chunked(fit, co)
            setattr(self, ref_attr, (co.copy(), k, use_right))
            setattr(self, age_attr, 0)
            return k
        setattr(self, age_attr, age)
        self._last_k_delta_step = max(float(getattr(self, "_last_k_delta_step", 0.0)), max_step)
        fit.set_k_single(True)
        try:
            if use_right:
                k = kref + fit._exchange_delta(d)
            else:
                k = self._k_midpoint_delta(fit, cr, d, kref)
        finally:
            fit.set_k_single(False)
        return k

    def _k_uks_pair(self, fit: DensityFit, slot: str, coa: np.ndarray, cob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Spin-polarized exact exchange (K_a, K_b) with 1-pass midpoint incremental FP32 updates."""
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
            self._kref_uks_age[slot] = 0
            return ka, kb
        cra, crb, kra, krb = self._kref_uks[slot]
        if coa.shape != cra.shape or cob.shape != crb.shape:
            ka = self._get_k_factors_chunked(fit, coa) if na > 0 else np.zeros((nao, nao), dtype=np.float64)
            kb = self._get_k_factors_chunked(fit, cob) if nb > 0 else np.zeros((nao, nao), dtype=np.float64)
            return ka, kb
        da = None
        db = None
        max_step = 0.0
        if na > 0:
            wa, _, vta = np.linalg.svd(coa.T @ self._ovlp @ cra)
            da = coa @ (wa @ vta) - cra
            max_step = max(max_step, float(np.max(np.abs(da))))
        if nb > 0:
            wb, _, vtb = np.linalg.svd(cob.T @ self._ovlp @ crb)
            db = cob @ (wb @ vtb) - crb
            max_step = max(max_step, float(np.max(np.abs(db))))
        age = self._kref_uks_age.get(slot, 0) + 1
        if age >= 6 or max_step > 0.25:
            fit.set_k_single(False)
            ka = self._get_k_factors_chunked(fit, coa) if na > 0 else np.zeros((nao, nao), dtype=np.float64)
            kb = self._get_k_factors_chunked(fit, cob) if nb > 0 else np.zeros((nao, nao), dtype=np.float64)
            self._kref_uks[slot] = (coa.copy(), cob.copy(), ka, kb)
            self._kref_uks_age[slot] = 0
            return ka, kb
        self._kref_uks_age[slot] = age
        fit.set_k_single(True)
        try:
            ka = self._k_midpoint_delta(fit, cra, da, kra) if (na > 0 and da is not None) else kra
            kb = self._k_midpoint_delta(fit, crb, db, krb) if (nb > 0 and db is not None) else krb
        finally:
            fit.set_k_single(False)
        return ka, kb

    def _fock_rks(self, co: np.ndarray, *, delta_v_only: bool = False) -> tuple[np.ndarray, float, float, np.ndarray]:
        """Build RKS Fock matrix, total SCF energy, E_xc, and AO density for occupied orbitals co (nao, nocc)."""
        prof = self._scf_profile
        self._last_k_delta_step = 0.0
        dm = 2.0 * (co @ co.T)
        # In split host-spill mode, defer J so it rides on K_j's single PCIe pass over host B_j.
        k_j = self._k_j_scale
        split_j = (
            k_j != 0.0
            and not self.fit_j.direct
            and int(self.fit_j.b_device_cols) < int(self.fit_j.naux)
        )
        k_eff = np.zeros_like(dm)
        if split_j:
            t_j0 = time.perf_counter()
            self.fit_j.defer_j(dm)
            prof["t_j"] = prof.get("t_j", 0.0) + (time.perf_counter() - t_j0)
            t_kj0 = time.perf_counter()
            k_eff += k_j * self._k_rks_of(self.fit_j, co, "j")
            prof["t_k_j"] = prof.get("t_k_j", 0.0) + (time.perf_counter() - t_kj0)
            t_j1 = time.perf_counter()
            j_mat = self.fit_j.take_j()
            prof["t_j"] = prof.get("t_j", 0.0) + (time.perf_counter() - t_j1)
        else:
            t_j0 = time.perf_counter()
            j_mat = self.fit_j.get_j(dm)
            prof["t_j"] = prof.get("t_j", 0.0) + (time.perf_counter() - t_j0)
            if k_j != 0.0:
                t_kj0 = time.perf_counter()
                k_eff += k_j * self._k_rks_of(self.fit_j, co, "j")
                prof["t_k_j"] = prof.get("t_k_j", 0.0) + (time.perf_counter() - t_kj0)
        if 1.0 - k_j != 0.0:
            t_kx0 = time.perf_counter()
            k_eff += (1.0 - k_j) * self._k_rks_of(self.fit_x, co, "x")
            prof["t_k_x"] = prof.get("t_k_x", 0.0) + (time.perf_counter() - t_kx0)
        if self._split_srx:
            t_kxf0 = time.perf_counter()
            k_eff -= self.delta_srx * self._k_rks_of(self.fit_xf, co, "xf")
            prof["t_k_xf"] = prof.get("t_k_xf", 0.0) + (time.perf_counter() - t_kxf0)

        t_xc0 = time.perf_counter()
        x_rks = np.sqrt(2.0) * co
        vref_mode = 0
        v_arg: np.ndarray | tuple[np.ndarray, np.ndarray] = x_rks
        if self._vref_pending:
            vref_mode = 1
        elif self._vref is not None and delta_v_only:
            # Mode 2 projects the full occupied factor in FP64. Only the AO
            # product of the potential difference uses single precision.
            vref_mode = 2
        elif self._vref is not None and x_rks.shape == self._vref[1].shape:
            cr = self._vref[1]
            w_p, _, vt_p = np.linalg.svd(x_rks.T @ self._ovlp @ cr)
            ca = x_rks @ (w_p @ vt_p)
            vref_mode = 3
            v_arg = (ca - cr, ca + cr)
        self._sync_v72_xc()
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
            self.fit_j.set_v72_xc(0.0, 0.0, 0)
        if vref_mode == 1:
            self._vref = (vxc, None if delta_v_only else x_rks)
            self._vref_pending = False
        elif vref_mode in (2, 3):
            vxc += self._vref[0]
        prof["t_xc"] = prof.get("t_xc", 0.0) + (time.perf_counter() - t_xc0)

        e_emb, e_solv, v_env = _environment_energy_vmat(self.embedding, self.solvent, dm, is_final=False)
        self._last_e_solv = e_solv
        self._last_e_emb = e_emb

        f = self._hcore + j_mat - k_eff + vxc
        if v_env is not None:
            f = f + v_env
        e_scf = (
            self._enuc
            + float(np.einsum("ij,ji->", dm, self._hcore))
            + 0.5 * float(np.einsum("ij,ji->", dm, j_mat))
            - 0.5 * float(np.einsum("ij,ji->", dm, k_eff))
            + e_xc
            + e_solv
            + e_emb
        )
        return f, e_scf, e_xc, dm

    def _fock_uks(self, coa: np.ndarray, cob: np.ndarray):
        """Build UKS (fa, fb), total SCF energy, E_xc, and (dma, dmb) for occupied orbitals (coa, cob)."""
        prof = self._scf_profile
        nao = self.mol.nao
        na, nb = coa.shape[1], cob.shape[1]
        dma = coa @ coa.T if na > 0 else np.zeros((nao, nao), dtype=np.float64)
        dmb = cob @ cob.T if nb > 0 else np.zeros((nao, nao), dtype=np.float64)
        dmt = dma + dmb

        k_j = self._k_j_scale
        split_j = (
            k_j != 0.0
            and (na > 0 or nb > 0)
            and not self.fit_j.direct
            and int(self.fit_j.b_device_cols) < int(self.fit_j.naux)
        )
        ka_eff = np.zeros_like(dmt)
        kb_eff = np.zeros_like(dmt)
        if split_j:
            t_j0 = time.perf_counter()
            self.fit_j.defer_j(dmt)
            prof["t_j"] = prof.get("t_j", 0.0) + (time.perf_counter() - t_j0)
            t_kj0 = time.perf_counter()
            kaj, kbj = self._k_uks_pair(self.fit_j, "j", coa, cob)
            ka_eff += k_j * kaj
            kb_eff += k_j * kbj
            prof["t_k_j"] = prof.get("t_k_j", 0.0) + (time.perf_counter() - t_kj0)
            t_j1 = time.perf_counter()
            j_mat = self.fit_j.take_j()
            prof["t_j"] = prof.get("t_j", 0.0) + (time.perf_counter() - t_j1)
        else:
            t_j0 = time.perf_counter()
            j_mat = self.fit_j.get_j(dmt)
            prof["t_j"] = prof.get("t_j", 0.0) + (time.perf_counter() - t_j0)
            if k_j != 0.0:
                t_kj0 = time.perf_counter()
                kaj, kbj = self._k_uks_pair(self.fit_j, "j", coa, cob)
                ka_eff += k_j * kaj
                kb_eff += k_j * kbj
                prof["t_k_j"] = prof.get("t_k_j", 0.0) + (time.perf_counter() - t_kj0)
        if 1.0 - k_j != 0.0:
            t_kx0 = time.perf_counter()
            kax, kbx = self._k_uks_pair(self.fit_x, "x", coa, cob)
            ka_eff += (1.0 - k_j) * kax
            kb_eff += (1.0 - k_j) * kbx
            prof["t_k_x"] = prof.get("t_k_x", 0.0) + (time.perf_counter() - t_kx0)
        if self._two_scale_active:
            t_kxf0 = time.perf_counter()
            kaxf, kbxf = self._k_uks_pair(self.fit_xf, "xf", coa, cob)
            ka_eff -= self.delta_srx * kaxf
            kb_eff -= self.delta_srx * kbxf
            prof["t_k_xf"] = prof.get("t_k_xf", 0.0) + (time.perf_counter() - t_kxf0)
        if self._kref_uks_pending:
            self._kref_uks_pending = False

        t_xc0 = time.perf_counter()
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
        self._sync_v72_xc()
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
            self.fit_j.set_v72_xc(0.0, 0.0, 0)
        if vref_mode == 1:
            self._vref_uks = (va_xc.copy(), vb_xc.copy(), coa.copy(), cob.copy())
            self._vref_uks_pending = False
        elif vref_mode == 3:
            va_xc = self._vref_uks[0] + va_xc
            vb_xc = self._vref_uks[1] + vb_xc
        prof["t_xc"] = prof.get("t_xc", 0.0) + (time.perf_counter() - t_xc0)

        e_emb, e_solv, v_env = _environment_energy_vmat(self.embedding, self.solvent, dmt, is_final=False)
        self._last_e_solv = e_solv
        self._last_e_emb = e_emb

        fa = self._hcore + j_mat - ka_eff + va_xc
        fb = self._hcore + j_mat - kb_eff + vb_xc
        if v_env is not None:
            fa = fa + v_env
            fb = fb + v_env
        e_scf = (
            self._enuc
            + float(np.einsum("ij,ji->", dmt, self._hcore))
            + 0.5 * float(np.einsum("ij,ji->", dmt, j_mat))
            - 0.5 * float(np.einsum("ij,ji->", dma, ka_eff))
            - 0.5 * float(np.einsum("ij,ji->", dmb, kb_eff))
            + e_xc
            + e_solv
            + e_emb
        )
        return fa, fb, e_scf, e_xc, dma, dmb

    def _b32_env_guard(self) -> dict[str, str]:
        """Bound opportunistic external GPU caches (FP32 B cache & XC AO grid cache) under the unified planner."""
        updates: dict[str, str] = {}
        n = int(self.mol.nao)
        if os.environ.get("LOUPDFT_GTO_B32CACHE") is None:
            aux_tot = int(getattr(self.fit_j, "naux", 0)) + int(getattr(self.fit_x, "naux", 0))
            if 4 * n * n * aux_tot > (2048 << 20):
                updates["LOUPDFT_GTO_B32CACHE"] = "0"
        if os.environ.get("LOUPDFT_GTO_AOCACHE_GIB") is None and os.environ.get("LOUPDFT_GTO_AOCACHE") is None:
            # Cap gto_grid.cu external phi_cache_ so it never greedily gpuMallocs up to 90% board VRAM.
            if n >= 900:
                updates["LOUPDFT_GTO_AOCACHE_GIB"] = "0.5"
            elif n >= 500:
                updates["LOUPDFT_GTO_AOCACHE_GIB"] = "2.0"
        return updates

    def _run_scf_rks(self, dm0=None):
        from pyscf import scf as pyscf_scf

        if self._v10:
            # A failed second SCF must not leave the old response callable.
            self._clear_v10_result()

        self._scf_profile = dict(
            t_init=0.0, t_j=0.0, t_k_j=0.0, t_k_x=0.0, t_xc=0.0, t_eigh=0.0, t_diis=0.0, t_canon=0.0,
            n_iter_coarse=0, n_iter_fp32=0, n_iter_inc=0, n_iter_fp64=0,
        )
        t_init0 = time.perf_counter()
        nao = self.mol.nao
        nocc = self.mol.nelectron // 2
        if dm0 is None:
            if self.for_response:
                from .gto_scf import _minao_density

                dm0_mat = _minao_density(self._integral_mol)
            else:
                dm0_mat = pyscf_scf.hf.init_guess_by_minao(self._integral_mol)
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
        self._kref_j_age = self._kref_x_age = self._kref_xf_age = 0

        single = self.single_switch is not None
        use_inc_ref = self.conv_tol >= 1.0e-9 and self.conv_tol_grad >= 1.0e-6
        # Tight Log-RPA response needs FP64 energies and a final FP64 Fock.
        # Between these, reuse just the XC potential, never the K or density
        # changes. single_switch=None disables this along with early mixed SCF.
        delta_v_only = single and not use_inc_ref and self.for_response and self.mr_mode == "log_rpa"
        verify_v10 = False
        self._use_grid(self._coarse_grids if self._coarse_grids is not None else self._scf_grids)
        self.fit_j.set_k_single(single)
        self.fit_x.set_k_single(single)
        if self.fit_xf is not None:
            self.fit_xf.set_k_single(single)
        self.fit_j.set_xc_mode(0)

        converged = False
        e_scf = 0.0
        e_xc = 0.0
        n_iter = 0
        gmax = np.inf
        f = None
        with _scoped_env(self._b32_env_guard()):
            try:
                w0, u0 = np.linalg.eigh(0.5 * (dm0_mat + dm0_mat.T))
                keep = w0 > 1e-12 * max(float(w0.max()), 1e-300)
                co0 = u0[:, keep] * np.sqrt(0.5 * w0[keep]) if np.any(keep) else np.zeros((nao, 0))
                self._scf_profile["t_init"] = time.perf_counter() - t_init0
                f0, _, _, _ = self._fock_rks(co0)
                t_e0 = time.perf_counter()
                # Before convergence the fast path needs only occupied orbitals, unless a level shift is applied.
                part = nocc if self._fast and 0 < nocc < nao and not self.level_shift > 0. else None
                eps, c = self._eigh(f0, part)
                self._scf_profile["t_eigh"] += time.perf_counter() - t_e0

                diis_f: list[np.ndarray] = []
                diis_e: list[np.ndarray] = []
                diis_shifted = 0
                prev_fp64_gmax = np.inf
                e_prev: float | None = None
                fp32_fine_iters = 0
                prev_fp32_gmax = np.inf
                exact_thr = max(self.conv_tol_grad, 2.0e-5)
                polish1 = self._fast and self._v10
                eff_single_switch = (
                    min(self.single_switch, self.conv_tol_grad)
                    if (polish1 and self.single_switch is not None)
                    else (
                        min(self.single_switch, 2.5 * self.conv_tol_grad)
                        if (
                            self.single_switch is not None
                            and self.single_switch <= 2.0e-4
                            and self.conv_tol_grad >= 1.0e-6
                        )
                        else self.single_switch
                    )
                )

                for it in range(1, self.max_cycle + 1):
                    n_iter = it
                    co = c[:, :nocc]
                    on_fine = (self._coarse_grids is None) or (self._on_grid is not self._coarse_grids)
                    exact_now = (
                        (not single)
                        and on_fine
                        and (self._vref is None)
                        and (not self._vref_pending)
                        and (self._kref_j is None)
                        and (not self._kref_j_pending)
                        and (self._kref_x is None)
                        and (not self._kref_x_pending)
                        and (self._kref_xf is None)
                        and (not self._kref_xf_pending)
                    )
                    ref_build_now = (
                        (not single)
                        and on_fine
                        and (self._vref is None)
                        and (self._kref_j is None)
                        and (self._kref_x is None)
                        and (self._kref_xf is None)
                        and (self._vref_pending or self._kref_j_pending or self._kref_x_pending or self._kref_xf_pending)
                    )
                    if not on_fine:
                        self._scf_profile["n_iter_coarse"] += 1
                    elif single:
                        self._scf_profile["n_iter_fp32"] += 1
                    elif ref_build_now or exact_now:
                        self._scf_profile["n_iter_fp64"] += 1
                    else:
                        self._scf_profile["n_iter_inc"] += 1

                    f, e_scf, e_xc, dm = self._fock_rks(co, delta_v_only=delta_v_only)
                    t_d0 = time.perf_counter()
                    if self._fast_diis:
                        fco = f @ co
                        sco = self._ovlp @ co
                        fds = 2.0 * (fco @ sco.T)
                    else:
                        fds = f @ (dm @ self._ovlp)
                    err = fds - fds.T
                    gmax = float(np.max(np.abs(err)))
                    self._scf_profile["t_diis"] += time.perf_counter() - t_d0

                    # When an exact FP64 reference was just built and the orbital delta is <= 5e-4
                    # at standard tolerances (>= 1e-9 Ha, >= 1e-6 grad), FP32 midpoint delta error
                    # on dK/dVxc is <= 1e-10 Ha (100x below conv_tol=1e-8). Ultra-tight tolerances
                    # (< 1e-9 Ha or < 1e-6 grad) always finish with a full FP64 Fock rebuild.
                    tight_delta_ok = (
                        (not self._v10)  # v10 must retire the reference and verify exact F[D].
                        and (not single)
                        and on_fine
                        and (not exact_now)
                        and (not ref_build_now)
                        and (self.conv_tol >= 1.0e-9)
                        and (self.conv_tol_grad >= 1.0e-6)
                        and (self._last_k_delta_step <= 5.0e-4)
                    )
                    # Exact variational 1-cycle FP64 polish certificate: when FP32 converged so tightly
                    # that exact FP64 F[D] ALREADY satisfies gmax < conv_tol_grad AND the rigorous
                    # 2nd-order variational energy upper bound 2*||F_ov||_F^2 / gap < 0.1*conv_tol,
                    # skip the redundant incremental follow-up iteration while keeping <1e-9 Ha exact parity.
                    var_cert_ok = False
                    if (
                        (exact_now or ref_build_now)
                        and (not self._v10)
                        and (not self._fast)
                        and (not self.for_response)
                        and e_prev is None
                        and gmax < self.conv_tol_grad
                        and self.conv_tol >= 1.0e-9
                        and self.conv_tol_grad >= 1.0e-6
                        and nocc > 0
                        and nocc < nao
                    ):
                        gap_hl = float(eps[nocc] - eps[nocc - 1])
                        if gap_hl > 0.05:
                            f_ov = co.T @ f @ c[:, nocc:]
                            de_var_ub = 2.0 * float(np.sum(f_ov * f_ov)) / gap_hl
                            if de_var_ub < 0.1 * self.conv_tol:
                                var_cert_ok = True
                    if self._fp32_scf_only and on_fine and single:
                        stationary = (
                            e_prev is not None and abs(e_scf - e_prev) < self.conv_tol and gmax < self.conv_tol_grad
                        )
                        if stationary:
                            diis_f, diis_e = [*diis_f, f][-8:], [*diis_e, err][-8:]
                            t_e1 = time.perf_counter()
                            eps, c = self._eigh(_pulay_diis_rks(diis_f, diis_e))
                            self._scf_profile["t_eigh"] += time.perf_counter() - t_e1
                            converged = True
                            break
                        e_prev = e_scf
                    stationary = (
                        (exact_now or ref_build_now or tight_delta_ok) and e_prev is not None
                        and abs(e_scf - e_prev) < self.conv_tol and gmax < self.conv_tol_grad
                    )
                    if polish1 and not stationary and (exact_now or ref_build_now) and e_prev is None and gmax < self.conv_tol_grad:
                        # Fast mode: FP32 already converged below conv_tol_grad; one exact FP64 Fock
                        # build confirming gmax < conv_tol_grad plus the extra DIIS step below suffices.
                        stationary = True
                    if self._v10 and not self._fast:
                        # Recheck the nominal AO + energy test after a DIIS
                        # update and a fresh FP64 F[D]. Under a real RKS
                        # occupied-virtual rotation dE/dtheta_ai=4 Cv^T F Co;
                        # this gradient norm survives both semicanonical
                        # rotations, unlike an entrywise max in the AO frame.
                        stationary, verify_v10 = stationary and verify_v10, stationary
                        if stationary:
                            vo = c[:, nocc:].T @ (f @ co)
                            stationary = 4.0 * np.linalg.norm(vo) < self.conv_tol_grad
                    if stationary and self._fast:
                        # One more DIIS step replaces the canonicalization below: same cost, and the
                        # density error left by the loose gradient limit drops again.
                        diis_f, diis_e = [*diis_f, f][-8:], [*diis_e, err][-8:]
                        eps, c = self._eigh(_pulay_diis_rks(diis_f, diis_e))
                    if stationary or var_cert_ok:
                        if var_cert_ok:
                            # Update orbitals & eigenvalues from the exact FP64 Fock matrix (zero extra Fock build)
                            # so post-SCF correlation and response never inherit stale FP32 eigenpairs.
                            t_e1 = time.perf_counter()
                            eps, c = self._eigh(f)
                            self._scf_profile["t_eigh"] += time.perf_counter() - t_e1
                        converged = True
                        break

                    if single and on_fine:
                        fp32_fine_iters += 1
                    to_grid = (not on_fine) and (gmax < self.coarse_switch)
                    fp32_stalled = fp32_fine_iters >= 6 and gmax < 5.0e-4 and gmax > 0.92 * prev_fp32_gmax
                    to_double = (
                        single
                        and on_fine
                        and ((not self._fp32_scf_only) or fp32_fine_iters >= 8)
                        and (gmax < eff_single_switch or fp32_stalled or (fp32_fine_iters >= 14 and gmax < 2.0e-3))
                    )
                    if single and on_fine:
                        prev_fp32_gmax = min(prev_fp32_gmax, gmax)
                    # Keep DIIS and the FP64 energy across a mode-2 update.
                    # Retire the reference near convergence or after four
                    # updates; never certify convergence on the delta Fock.
                    if delta_v_only and self._vref is not None and (
                        gmax < 5.0 * self.conv_tol_grad or self._scf_profile["n_iter_inc"] >= 4
                        or it >= self.max_cycle - 2
                    ):
                        self._vref = None
                    to_exact = (
                        (not delta_v_only)
                        and (not single)
                        and on_fine
                        and (not ref_build_now)
                        and (not tight_delta_ok)
                        and (self._vref is not None or self._kref_j is not None or self._kref_x is not None or self._kref_xf is not None)
                        and (gmax < exact_thr)
                    )

                    if diis_shifted > 0 and (exact_now or (delta_v_only and not single and on_fine)):
                        n_pure = len(diis_f) - diis_shifted
                        if n_pure >= 2 or (n_pure >= 1 and gmax > 0.90 * prev_fp64_gmax):
                            diis_f = diis_f[diis_shifted:]
                            diis_e = diis_e[diis_shifted:]
                            diis_shifted = 0
                        else:
                            prev_fp64_gmax = min(prev_fp64_gmax, gmax)

                    t_d1 = time.perf_counter()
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
                    self._scf_profile["t_diis"] += time.perf_counter() - t_d1

                    t_e1 = time.perf_counter()
                    # The shift above starts after cycle 25 and needs the virtual orbitals of cycle 25.
                    eps, c = self._eigh(f_diis, part if it < 25 else None)
                    self._scf_profile["t_eigh"] += time.perf_counter() - t_e1

                    if to_grid:
                        self._use_grid(self._scf_grids)
                        diis_f, diis_e = [], []
                        diis_shifted = 0
                        prev_fp64_gmax = np.inf
                        e_prev = None
                    elif to_double or to_exact:
                        keep_subspace = len(diis_f) > 0 and gmax <= (2.0e-3 if polish1 else 2.0e-4)
                        if to_double:
                            single = False
                            self.fit_j.set_k_single(False)
                            self.fit_x.set_k_single(False)
                            if self.fit_xf is not None:
                                self.fit_xf.set_k_single(False)
                            # Only standard tolerances permit midpoint K and density updates.
                            self._vref_pending = (use_inc_ref or delta_v_only) and not polish1
                            self._kref_j_pending = use_inc_ref and (self._k_j_scale != 0.0) and not polish1
                            self._kref_x_pending = use_inc_ref and (self._k_j_scale != 1.0) and not polish1
                            self._kref_xf_pending = use_inc_ref and self._split_srx and not polish1
                            if not polish1 and gmax > max(2.0e-4, exact_thr):
                                keep_subspace = False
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
                        e_prev = e_scf if (
                            exact_now or ref_build_now or tight_delta_ok or (delta_v_only and not single)
                            or (self._fp32_scf_only and on_fine and single)
                        ) else None
            finally:
                self.fit_j.set_k_single(False)
                self.fit_x.set_k_single(False)
                if self.fit_xf is not None:
                    self.fit_xf.set_k_single(False)
                self.fit_j.set_xc_mode(0)
                self._kref_j = self._kref_x = self._kref_xf = self._vref = None
                self._kref_j_pending = self._kref_x_pending = self._kref_xf_pending = self._vref_pending = False
                self._kref_j_age = self._kref_x_age = self._kref_xf_age = 0
                self._use_grid(self._scf_grids)

        # Canonicalize occupied and virtual blocks of exact FP64 F[D_final] without changing D_final.
        t_c0 = time.perf_counter()
        if not converged or f is None:
            f, e_scf, e_xc, dm_f = self._fock_rks(c[:, :nocc])
            fds = f @ (dm_f @ self._ovlp)
            gmax = float(np.max(np.abs(fds - fds.T)))
        # Finalize solvent/embedding state at converged density (includes SMD non-electrostatic e_cds & polarizer final).
        if self.solvent is not None or self.embedding is not None:
            dm_fin = 2.0 * (c[:, :nocc] @ c[:, :nocc].T)
            if self.embedding is not None:
                ee_fin, _ = self.embedding.energy_vmat(dm_fin, is_final=True)
                e_scf += float(ee_fin) - self._last_e_emb
                self._last_e_emb = float(ee_fin)
            if self.solvent is not None:
                es_fin, _ = self.solvent.energy_vmat(dm_fin, is_final=True)
                e_scf += float(es_fin) - self._last_e_solv
                self._last_e_solv = float(es_fin)
        if not (self._fast and converged):
            if c.shape[1] < self._ovlp.shape[0]:
                eps, c = self._eigh(f)
            f_mo = c.T @ f @ c
            eo_can, uo_can = np.linalg.eigh(0.5 * (f_mo[:nocc, :nocc] + f_mo[:nocc, :nocc].T))
            if nocc < self.mol.nao:
                ev_can, uv_can = np.linalg.eigh(0.5 * (f_mo[nocc:, nocc:] + f_mo[nocc:, nocc:].T))
                c = np.hstack([c[:, :nocc] @ uo_can, c[:, nocc:] @ uv_can])
                eps = np.concatenate([eo_can, ev_can])
            else:
                c = c[:, :nocc] @ uo_can
                eps = eo_can
        self._scf_profile["t_canon"] = time.perf_counter() - t_c0

        occ = np.zeros(self.mol.nao, dtype=np.float64)
        occ[:nocc] = 2.0
        self.mo_coeff, self.mo_energy, self.mo_occ = c, eps, occ
        self.e_scf = e_scf
        self.converged = converged
        self.last_scf_grad_max = float(gmax)
        return e_scf, e_xc, eps, c, converged, n_iter

    def _run_scf_uks(self, dm0=None):
        from pyscf import scf as pyscf_scf

        self._scf_profile = dict(
            t_init=0.0, t_j=0.0, t_k_j=0.0, t_k_x=0.0, t_xc=0.0, t_eigh=0.0, t_diis=0.0, t_canon=0.0,
            n_iter_coarse=0, n_iter_fp32=0, n_iter_inc=0, n_iter_fp64=0,
        )
        t_init0 = time.perf_counter()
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
        self._kref_uks_age = {}

        single = self.single_switch is not None
        uks_single_switch = self.single_switch if single else 0.0
        self._use_grid(self._coarse_grids if self._coarse_grids is not None else self._scf_grids)
        self.fit_j.set_k_single(single)
        self.fit_x.set_k_single(single)
        if self.fit_xf is not None:
            self.fit_xf.set_k_single(single)
        self.fit_j.set_xc_mode(0)

        converged = False
        e_scf = 0.0
        e_xc = 0.0
        n_iter = 0
        gmax = np.inf
        fa = fb = None
        with _scoped_env(self._b32_env_guard()):
            try:
                wa0, ua0 = np.linalg.eigh(0.5 * (dm_a0 + dm_a0.T))
                wb0, ub0 = np.linalg.eigh(0.5 * (dm_b0 + dm_b0.T))
                ka0_m = wa0 > 1e-12 * max(float(wa0.max()), 1e-300)
                kb0_m = wb0 > 1e-12 * max(float(wb0.max()), 1e-300)
                coa0 = ua0[:, ka0_m] * np.sqrt(wa0[ka0_m]) if (na > 0 and np.any(ka0_m)) else np.zeros((nao, 0))
                cob0 = ub0[:, kb0_m] * np.sqrt(wb0[kb0_m]) if (nb > 0 and np.any(kb0_m)) else np.zeros((nao, 0))
                self._scf_profile["t_init"] = time.perf_counter() - t_init0
                fa0, fb0, _, _, _, _ = self._fock_uks(coa0, cob0)
                t_e0 = time.perf_counter()
                eps_a, ca = self._eigh(fa0)
                eps_b, cb = self._eigh(fb0)
                self._scf_profile["t_eigh"] += time.perf_counter() - t_e0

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
                    on_fine = (self._coarse_grids is None) or (self._on_grid is not self._coarse_grids)
                    exact_now = (
                        (not single)
                        and on_fine
                        and (self._vref_uks is None)
                        and (not self._vref_uks_pending)
                        and (self._kref_uks is None)
                        and (not self._kref_uks_pending)
                    )
                    if not on_fine:
                        self._scf_profile["n_iter_coarse"] += 1
                    elif single:
                        self._scf_profile["n_iter_fp32"] += 1
                    elif not exact_now:
                        self._scf_profile["n_iter_inc"] += 1
                    else:
                        self._scf_profile["n_iter_fp64"] += 1

                    fa, fb, e_scf, e_xc, dma, dmb = self._fock_uks(coa, cob)
                    t_d0 = time.perf_counter()
                    fads = fa @ (dma @ self._ovlp)
                    ga = fads - fads.T
                    fbds = fb @ (dmb @ self._ovlp)
                    gb = fbds - fbds.T
                    gmax = max(float(np.max(np.abs(ga))), float(np.max(np.abs(gb))))
                    self._scf_profile["t_diis"] += time.perf_counter() - t_d0

                    if exact_now and e_prev is not None and abs(e_scf - e_prev) < self.conv_tol and gmax < self.conv_tol_grad:
                        converged = True
                        break

                    if single and on_fine:
                        fp32_fine_iters += 1
                    to_grid = (not on_fine) and (gmax < self.coarse_switch)
                    fp32_stalled = fp32_fine_iters >= 8 and gmax < 5.0e-4 and gmax > 0.92 * prev_fp32_gmax
                    to_double = (
                        single
                        and on_fine
                        and (gmax < uks_single_switch or fp32_stalled or (fp32_fine_iters >= 20 and gmax < 2.0e-3))
                    )
                    if single and on_fine:
                        prev_fp32_gmax = min(prev_fp32_gmax, gmax)
                    to_exact = (
                        (not single)
                        and on_fine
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

                    t_d1 = time.perf_counter()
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
                    self._scf_profile["t_diis"] += time.perf_counter() - t_d1

                    t_e1 = time.perf_counter()
                    eps_a, ca = self._eigh(fa_d)
                    eps_b, cb = self._eigh(fb_d)
                    self._scf_profile["t_eigh"] += time.perf_counter() - t_e1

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
                self._kref_uks_age = {}
                self._use_grid(self._scf_grids)

        # Canonicalize occupied and virtual blocks of exact FP64 F_a, F_b without changing D_a, D_b.
        t_c0 = time.perf_counter()
        if not converged or fa is None or fb is None:
            fa, fb, e_scf, e_xc, dma_f, dmb_f = self._fock_uks(ca[:, :na], cb[:, :nb])
            fads = fa @ (dma_f @ self._ovlp)
            fbds = fb @ (dmb_f @ self._ovlp)
            gmax = max(float(np.max(np.abs(fads - fads.T))), float(np.max(np.abs(fbds - fbds.T))))
        # Finalize solvent/embedding state at converged density (includes SMD non-electrostatic e_cds & polarizer final).
        if self.solvent is not None or self.embedding is not None:
            dma_fin = ca[:, :na] @ ca[:, :na].T if na > 0 else np.zeros((nao, nao), dtype=np.float64)
            dmb_fin = cb[:, :nb] @ cb[:, :nb].T if nb > 0 else np.zeros((nao, nao), dtype=np.float64)
            dmt_fin = dma_fin + dmb_fin
            if self.embedding is not None:
                ee_fin, _ = self.embedding.energy_vmat(dmt_fin, is_final=True)
                e_scf += float(ee_fin) - self._last_e_emb
                self._last_e_emb = float(ee_fin)
            if self.solvent is not None:
                es_fin, _ = self.solvent.energy_vmat(dmt_fin, is_final=True)
                e_scf += float(es_fin) - self._last_e_solv
                self._last_e_solv = float(es_fin)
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
        self._scf_profile["t_canon"] = time.perf_counter() - t_c0

        occa = np.zeros(nao, dtype=np.float64)
        occb = np.zeros(nao, dtype=np.float64)
        occa[:na] = 1.0
        occb[:nb] = 1.0
        self.mo_coeff = (ca, cb)
        self.mo_energy = (eps_a, eps_b)
        self.mo_occ = (occa, occb)
        self.e_scf = e_scf
        self.converged = converged
        self.last_scf_grad_max = float(gmax)
        return e_scf, e_xc, (eps_a, eps_b), (ca, cb), converged, n_iter

    def _select_corr_backend(self, nocc_act: int, nvirt_act: int) -> str:
        """Select v7 post-SCF correlation backend: 'ri' (in-core), 'ri_tiled' (middle tier), or 'thc' (Theta-only)."""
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

        can_thc = (
            has_thc_api
            and self.fit_j is not None
            and len(self.fit_j.gpus) <= 1
            and self.fit_j.fit_method == "dense"
            and not self.fit_j.direct
        )
        if mode == "on":
            if not has_thc_api:
                raise NotImplementedError(f"{sym} is not compiled in this libloupdft.so")
            if not can_thc:
                raise ValueError("TenXCV7 THC requires a single-GPU stored dense fit_j")
            return "thc"

        naux = int(self.fit_j.naux)
        nao = int(self.mol.nao)
        natm = int(self.mol.natm)
        elem_bytes = 4 if self.ozaki_slices == -1 else 8
        spin_mult = 2 if self.unrestricted else 1
        ne2_b = 8 * naux * naux
        bia_bytes = naux * int(nocc_act) * int(nvirt_act) * elem_bytes * spin_mult

        # Query exact live arena headroom inside fit_j (plus free GPU headroom when PostScfArenaGuard
        # decouples post-SCF correlation from fit_j's SCF arena after _release_fit_x()).
        st_j = self.fit_j.arena_stats()
        used_j, cap_j = int(st_j["used"]), int(st_j["capacity"])
        arena_free_j = max(0, cap_j - used_j) if cap_j > 0 else 0
        eff_free_j = arena_free_j
        if self._fit_j_corr_decoupled and os.environ.get("LOUPDFT_V7_DECOUPLE_CORR_ARENA", "1") != "0":
            free_gpu, _, _ = _gpu_room_bytes(-1)
            if free_gpu > 0:
                eff_free_j = max(arena_free_j, int(0.85 * free_gpu))
        dyson_per_w = int((3.0 if elem_bytes == 4 else 12.0) * ne2_b * (2.9 if self.unrestricted else 1.0))
        dyson_min = 4 * ne2_b + min(self.nomega, 2) * dyson_per_w + (192 << 20)
        dyson_min_tiled = 4 * ne2_b + dyson_per_w + (256 << 20)
        ri_incore_fits = (cap_j <= 0) or (bia_bytes <= int(0.85 * max(0, eff_free_j - dyson_min)))
        ri_tiled_fits = (cap_j <= 0) or (eff_free_j >= dyson_min_tiled)

        tiled_env = os.environ.get("LOUPDFT_V7_RI_TILED", "auto").strip().lower() or "auto"
        prefer_fused_tiled = (
            tiled_env == "auto"
            and self._fit_j_corr_decoupled
            and elem_bytes == 4
            and (not self.unrestricted)
            and bia_bytes > (512 << 20)
            and ri_tiled_fits
        )
        if mode == "off" or self.ozaki_slices > 0 or not can_thc:
            if tiled_env in ("1", "on", "true", "yes"):
                return "ri_tiled"
            if tiled_env in ("0", "off", "false", "no"):
                return "ri"
            if prefer_fused_tiled:
                return "ri_tiled"
            return "ri" if ri_incore_fits else "ri_tiled"

        # Auto mode: exact RI -> exact single-pass fused tiled RI -> Theta-only THC only when truly cheaper AND fits.
        if tiled_env in ("1", "on", "true", "yes"):
            return "ri_tiled"
        if prefer_fused_tiled:
            return "ri_tiled"
        if ri_incore_fits and (nao < 1600 or nocc_act <= 6):
            return "ri"

        # FLOP and VRAM comparison between exact RI / tiled RI and Theta-only THC (recalibrated on sm_89 molecular data:
        # exact RI & tiled RI stay faster & exact through C48/C52/C60/ovalene; THC requires both arena fit and win).
        nmu_raw = max(10.5 * nao, 85.0 * natm)
        thc_mros_mult = 6 if self.unrestricted else 4
        thc_need = int(
            max(
                thc_mros_mult * elem_bytes * nmu_raw * nmu_raw + 2 * elem_bytes * naux * nmu_raw + 6 * ne2_b,
                8 * ne2_b + dyson_per_w,
            )
            + (256 << 20)
        )
        thc_fits = (cap_j <= 0) or (arena_free_j >= thc_need)

        no = float(max(1, nocc_act))
        nv = float(max(1, nvirt_act))
        nodes = float(self.nomega) + (
            28.0 if (self.mr_mode == "diff" and self._corr_mr_weight != 0.0 and self._corr_omega_hi > 0.0) else 0.0
        )
        # Tensor-core FP32 RI Pi0 contraction runs at ~6-8x higher effective throughput than FP64 THC setup/TRSM.
        tc_factor = 0.18 if elem_bytes == 4 else 1.0
        w_ri = tc_factor * nodes * no * nv * float(naux * naux)
        w_thc = 2.5 * (nmu_raw ** 3) + 2.0 * float(nao) * float(naux) * nmu_raw + tc_factor * nodes * (
            nmu_raw * nmu_raw * float(naux)
        )
        if ri_incore_fits and (not thc_fits or w_ri <= w_thc):
            return "ri"
        if ri_tiled_fits and (not thc_fits or nao < 1600 or w_ri <= w_thc):
            return "ri_tiled"
        return "thc" if thc_fits else ("ri_tiled" if ri_tiled_fits else "thc")

    def _should_use_thc(self, nocc_act: int, nvirt_act: int) -> bool:
        """Compatibility wrapper returning True iff `_select_corr_backend` selects AO-LS-THC."""
        return self._select_corr_backend(nocc_act, nvirt_act) == "thc"

    @property
    def fit(self):
        """Alias for fit_j so ImplicitSolvent and Embedding interoperate with TenXCV7."""
        return self.fit_j

    def make_rdm1(self) -> np.ndarray:
        """Return converged AO 1-RDM: (nao, nao) for RKS or (2, nao, nao) [dm_a, dm_b] for UKS."""
        if self.mo_coeff is None:
            raise RuntimeError("Run kernel() or run_scf_only() before make_rdm1()")
        if self._v10:
            self._validate_v10(reuse=True)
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

    def _ao_cache_env(self) -> dict[str, str]:
        """Bound the external AO grid cache independently of the fit arenas."""
        if self.for_response and not os.environ.get("LOUPDFT_GTO_AOCACHE_GIB"):
            return {"LOUPDFT_GTO_AOCACHE_GIB": str(self._ao_limit_gib)}
        return {}

    def run_scf_only(self, dm0=None) -> float:
        """Return the GKS reference energy ``e_scf`` without post-SCF correlation."""
        self._validate_sigma2_consistency()
        if self._v10:
            self._validate_v10(reuse=True)
        if self.fit_j is None:
            self.build()
        else:
            if self.fit_x is None:
                self._ensure_fit_x(for_response=self.for_response)
            if self._split_srx and self.fit_xf is None:
                self._ensure_fit_xf(for_response=self.for_response)
        t0 = time.perf_counter()
        with _scoped_env(self._ao_cache_env()):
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
        self.corr_backend = "none"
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
            e_solv=self._last_e_solv,
            e_emb=self._last_e_emb,
        )
        return e_scf

    def kernel(self, dm0=None) -> TenXCV7Result:
        t_kernel0 = time.perf_counter()
        self._validate_sigma2_consistency()
        if self._v10:
            self._validate_v10(reuse=True)
        if self.fit_j is None:
            self.build()
        else:
            if self.fit_x is None:
                self._ensure_fit_x(for_response=self.for_response)
            if self._split_srx and self.fit_xf is None:
                self._ensure_fit_xf(for_response=self.for_response)
        self.used_thc = False
        self.corr_backend = "none"

        t_scf0 = time.perf_counter()
        with _scoped_env(self._ao_cache_env()):
            if not self.unrestricted:
                e_scf, e_xc, eps, c, conv, n_iter = self._run_scf_rks(dm0=dm0)
                mo_e, mo_c = eps, c
            else:
                e_scf, e_xc, (eps_a, eps_b), (ca, cb), conv, n_iter = self._run_scf_uks(dm0=dm0)
                mo_e, mo_c = (eps_a, eps_b), (ca, cb)
        t_scf = time.perf_counter() - t_scf0

        # Capture SCF arena peaks before releasing fit_x (retain fit_x when for_response=True).
        st_j_scf = self.fit_j.arena_stats()
        fit_j_used_scf, fit_j_hw_scf, fit_j_cap = (
            int(st_j_scf["used"]),
            int(st_j_scf["high_water"]),
            int(st_j_scf["capacity"]),
        )
        if self.fit_x is not None:
            st_x_scf = self.fit_x.arena_stats()
            fit_x_used_scf, fit_x_hw_scf, fit_x_cap = (
                int(st_x_scf["used"]),
                int(st_x_scf["high_water"]),
                int(st_x_scf["capacity"]),
            )
        else:
            fit_x_used_scf = fit_x_hw_scf = fit_x_cap = 0
        t_rel0 = time.perf_counter()
        if not self.for_response:
            self._release_fit_xf(drain_pool=False)
            self._release_fit_x(drain_pool=True)
        t_release_x = time.perf_counter() - t_rel0

        self.fit_j.reset_arena_high_water()
        t_corr_wall0 = time.perf_counter()
        t_thc_init = 0.0
        thc_info: dict[str, Any] = {}
        empty_corr = dict(
            ec_drpa=0.0,
            ec_dyson=0.0,
            ec_mr_os=0.0,
            ec_os_hi=0.0,
            ec_os_lo=0.0,
            x_min=0.0,
            ec_sosex=0.0,
            t_grid=0.0,
            t_bia=0.0,
            t_dyson=0.0,
            t_mros=0.0,
        )

        with _scoped_env(self._b32_env_guard()):
            if not self.unrestricted:
                mol = self._integral_mol
                nocc = mol.nelectron // 2
                ncore = num_core_orbitals(mol) if self.frozen_core else 0
                ncore = min(ncore, max(0, nocc - 1))
                co_full = c[:, :nocc]
                cv = c[:, nocc:]
                eo_act = eps[ncore:nocc]
                ev = eps[nocc:]
                if eo_act.size > 0 and ev.size > 0:
                    dmin = max(1e-4, float(ev.min() - eo_act.max()))
                    dmax = max(dmin + 1.0, float(ev.max() - eo_act.min()))
                    om, wt = imaginary_freq_quadrature(self.nomega, dmin, dmax)
                    backend = self._select_corr_backend(int(eo_act.size), int(ev.size))
                    self.corr_backend = backend
                    if backend == "thc":
                        self.used_thc = True
                        thc_env = {} if os.environ.get("LOUPDFT_GTO_UNPACK_MB") else {
                            "LOUPDFT_GTO_UNPACK_MB": str(self._unpack_j_mb)
                        }
                        t_ti0 = time.perf_counter()
                        with _scoped_env(thc_env), ThcFit(self.fit_j, theta_only=True) as thc_j:
                            t_thc_init = time.perf_counter() - t_ti0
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
                                mr_mode_int=self._v72_mr_mode_int,
                                mr_eta=self.mr_eta,
                            )
                            thc_info = thc_j.info_ex()
                    else:
                        ri_env = {"LOUPDFT_V7_RI_TILED": "1" if backend == "ri_tiled" else "0"}
                        with _scoped_env(ri_env):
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
                                mr_mode_int=self._v72_mr_mode_int,
                                mr_eta=self.mr_eta,
                            )
                else:
                    corr = dict(empty_corr)
            else:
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
                    backend = self._select_corr_backend(noc_max, nv_max)
                    self.corr_backend = backend
                    if backend == "thc":
                        self.used_thc = True
                        thc_env = {} if os.environ.get("LOUPDFT_GTO_UNPACK_MB") else {
                            "LOUPDFT_GTO_UNPACK_MB": str(self._unpack_j_mb)
                        }
                        t_ti0 = time.perf_counter()
                        with _scoped_env(thc_env), ThcFit(self.fit_j, theta_only=True) as thc_j:
                            t_thc_init = time.perf_counter() - t_ti0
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
                                mr_mode_int=self._v72_mr_mode_int,
                                mr_eta=self.mr_eta,
                                s_ao=self._ovlp if self.sosex_mode != 0 else None,
                                sosex_mode=self.sosex_mode,
                            )
                            thc_info = thc_j.info_ex()
                    else:
                        ri_env = {"LOUPDFT_V7_RI_TILED": "1" if backend == "ri_tiled" else "0"}
                        with _scoped_env(ri_env):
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
                                mr_mode_int=self._v72_mr_mode_int,
                                mr_eta=self.mr_eta,
                                s_ao=self._ovlp if self.sosex_mode != 0 else None,
                                sosex_mode=self.sosex_mode,
                            )
                else:
                    corr = dict(empty_corr)

        t_corr_wall = time.perf_counter() - t_corr_wall0
        v7_stats = _v7_last_stats(self.fit_j) if self.corr_backend != "none" else {}
        st_j_corr = self.fit_j.arena_stats()
        fit_j_used_corr = int(st_j_corr["used"])
        hw_phases = v7_stats.get("arena_hw_bytes", {})
        fit_j_hw_corr = max(
            int(st_j_corr["high_water"]),
            max((int(v) for v in hw_phases.values()), default=0),
        )
        t_kernel_wall = time.perf_counter() - t_kernel0

        timings = dict(
            t_build=self._t_build,
            t_scf=t_scf,
            t_release_x=t_release_x,
            t_thc_init=t_thc_init,
            t_corr_wall=t_corr_wall,
            t_grid=corr["t_grid"],
            t_bia=corr["t_bia"],
            t_dyson=corr["t_dyson"],
            t_mros=corr["t_mros"],
        )
        for k, v in v7_stats.get("timings", {}).items():
            if k.startswith("t_"):
                timings[k] = v

        self.last_profile = dict(
            corr_backend=self.corr_backend,
            used_thc=self.used_thc,
            for_response=self.for_response,
            t_kernel_wall=t_kernel_wall,
            build=dict(self._build_timings),
            scf=dict(self._scf_profile),
            corr=dict(v7_stats),
            thc=dict(thc_info),
            arena=dict(
                fit_j_cap=int(fit_j_cap),
                fit_j_used_scf=int(fit_j_used_scf),
                fit_j_hw_scf=int(fit_j_hw_scf),
                fit_j_used_corr=int(fit_j_used_corr),
                fit_j_hw_corr=int(fit_j_hw_corr),
                fit_x_cap=int(fit_x_cap),
                fit_x_used_scf=int(fit_x_used_scf),
                fit_x_hw_scf=int(fit_x_hw_scf),
            ),
            scf_grad_max=float(self.last_scf_grad_max),
        )

        e_tot = e_scf + corr["ec_dyson"] + corr["ec_sosex"] + self._corr_mr_weight * corr["ec_mr_os"]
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
            timings=timings,
            e_c_sosex=corr["ec_sosex"],
            e_solv=self._last_e_solv,
            e_emb=self._last_e_emb,
        )
        return self.result

    def giao_shielding(self, **kwargs):
        """Return GIAO shielding tensors in ppm, shape ``(nsites, 3, 3)``.

        Sites are nuclei unless ``probes`` is supplied. For v10, a successful
        correlated response also sets ``e_tot`` to the full molecular energy.
        """
        if self.mo_coeff is None:
            self.for_response = True
            self.run_scf_only()
        from .tenxc_v7_nmr import giao_shielding

        if self._fast:
            kwargs.setdefault("tol", _V10_FAST_TOL)
        return giao_shielding(self, **kwargs)

    def nuc_grad_scf(self, **kwargs) -> np.ndarray:
        """Tier-1 exact analytic GPU nuclear gradient (natm, 3) Ha/Bohr of TenXC v7 GKS-SCF energy."""
        if self.mo_coeff is None:
            self.for_response = True
            self.run_scf_only()
        from .tenxc_v7_grad import nuc_grad_scf

        return nuc_grad_scf(self, **kwargs)

    def nuc_grad(self, *, correlated: bool = True, **kwargs):
        """Native GPU analytic nuclear gradient (natm, 3) Ha/Bohr of TenXC v7 (Tier-1 SCF or Tier-2 correlated)."""
        if self.mo_coeff is None:
            self.for_response = True
            self.run_scf_only()
        if not correlated:
            return self.nuc_grad_scf(**kwargs)
        from .tenxc_v7_grad import nuc_grad_correlated

        return nuc_grad_correlated(self, **kwargs)
