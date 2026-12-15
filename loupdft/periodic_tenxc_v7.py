"""Native GPU Periodic Plane-Wave TenXC v7.1 Python interface.

Fuses the locked Team 4 + Team 5 Loup-Parquet periodic winners:
  1. SEX-1shot (W_0 = W[r2SCAN], zero outer DDH loop) with exact metallic screening safeguards,
  2. Pure LR-only LR-ph-Dyson (Full-PGG at omega_lo=0.45 default, plus exact-FFT PGG+UEG(c_s=1.0),
     Iso-PGG, and dRPA controls) with neutral-X(iw) rALDA floor max(x, 0) enforced uniformly in
     both nspin=1 and nspin=2 and q=0 ISDF G=0 projection,
  3. Exact resummed metallic singles rSE(inf) (von Neumann trace inequality),
  4. Optional Periodic MR-OS-Ring (mr_mode="ring", zero sigma^2, strictly O(N_k N_mu^3)) paired
     with exact UEG-matched SR-r2SCAN correlation for 3d cathodes, itinerant metals, and 3d magnets.

Usage::

    from loupdft.periodic_tenxc_v7 import periodic_tenxc_v7, periodic_tenxc_v7_tm
    r = periodic_tenxc_v7(sys)          # pure LR-only TenXC v7.1 (SEX-1shot + Full-PGG, omega_lo=0.45)
    r_tm = periodic_tenxc_v7_tm(sys)    # TenXC v7.1-TM (+ MR-OS-Ring, omega_hi=2.20, alpha_mr=1.0)
"""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np

from ._lib import check, lib, ptr

_V7_CONFIGURED = False

_SEX_MODE_MAP = {
    "frozen": 0,
    "1shot": 1,
    "sex_1shot": 1,
    "scf": 2,
    "sex_scf": 2,
}

_LR_MODE_MAP = {
    "drpa": 0,
    "full_pgg": 1,
    "pgg_ueg": 2,
    "iso_pgg": 3,
}

_MR_MODE_MAP = {
    "none": 0,
    "ring": 1,
    "mr_os_ring": 1,
}

_RSE_MODE_MAP = {
    "resum": 1,
    "rse_inf": 1,
    "pt2": 2,
    "semicanonical": 2,
}

_ISDF_PI_MAP = {
    "auto": -1,
    "fft": 0,
    "exact": 0,
    "isdf": 1,
}

_VALUE_NAMES = (
    "e_one",
    "e_hartree",
    "e_ewald",
    "e_x_lr",
    "e_x_sr",
    "e_x_sr_semilocal",
    "e_c_sr_semilocal",
    "e_smearing",
    "e_base",
    "e_c_rse",
    "e_c_drpa_body",
    "e_c_drpa_head_wings",
    "e_c_drpa",
    "e_c_dyson_body",
    "e_c_dyson_head_wings",
    "e_c_dyson",
    "e_c_mr_ring",
    "e_tot",
    "gap_r2scan",
    "gap_sex_1shot",
    "gap",
    "eps_inf_rpa_x",
    "eps_inf_rpa_y",
    "eps_inf_rpa_z",
    "eps_inf_px_x",
    "eps_inf_px_y",
    "eps_inf_px_z",
    "omega_p2_x",
    "omega_p2_y",
    "omega_p2_z",
    "w_lr_00_ratio",
    "e_x_lr_quad",
    "k_tf2",
    "mag_sex",
    "commutator_norm",
    "delta_e",
    "isdf_rank_rel_err",
)

_COUNT_NAMES = (
    "sex_iterations",
    "nk",
    "nbands",
    "nspin",
    "ncore",
    "nq",
    "ng_lr_max",
    "nomega",
    "n_mu",
    "flags_used",
    "n_w_updates",
    "sex_status_code",
    "sex_stop_reason_code",
    "isdf_rank_status_code",
)

_SEX_STATUS_NAMES = {
    0: "disabled",
    1: "oneshot_complete",
    2: "converged",
    3: "max_iter_reached",
}

_SEX_STOP_REASON_NAMES = {
    0: "disabled",
    1: "oneshot_complete",
    2: "tolerance_met",
    3: "max_iter_reached",
}

_ISDF_RANK_STATUS_NAMES = {
    0: "unchecked",
    1: "passed",
    2: "escalated_passed",
    3: "above_tol",
}


def _ensure_v7_bindings():
    global _V7_CONFIGURED
    L = lib()
    if _V7_CONFIGURED:
        return L
    L.ldft_system_tenxc_v7.argtypes = [
        ctypes.c_void_p,  # s
        ctypes.c_int,     # sex_mode
        ctypes.c_int,     # lr_mode
        ctypes.c_int,     # mr_mode
        ctypes.c_int,     # rse_mode
        ctypes.c_int,     # ncore
        ctypes.c_int,     # max_sex_iter
        ctypes.c_double,  # etol
        ctypes.c_double,  # gtol
        ctypes.c_double,  # omega_x
        ctypes.c_double,  # omega_lo
        ctypes.c_double,  # omega_hi
        ctypes.c_double,  # a_sr
        ctypes.c_double,  # alpha_mr
        ctypes.c_double,  # c_s
        ctypes.c_double,  # vtau_floor
        ctypes.c_int,     # nomega
        ctypes.c_double,  # pcut_sigma
        ctypes.c_int,     # n_mu
        ctypes.c_int,     # use_isdf_pi
        ctypes.c_int,     # flags
        ctypes.c_void_p,  # values[37]
        ctypes.c_void_p,  # counts[14]
    ]
    L.ldft_system_tenxc_v7.restype = ctypes.c_int
    if hasattr(L, "ldft_system_tenxc_v7_fixed_isdf"):
        L.ldft_system_tenxc_v7_fixed_isdf.argtypes = [
            ctypes.c_void_p,  # s
            ctypes.c_int,     # sex_mode
            ctypes.c_int,     # lr_mode
            ctypes.c_int,     # mr_mode
            ctypes.c_int,     # rse_mode
            ctypes.c_int,     # ncore
            ctypes.c_int,     # max_sex_iter
            ctypes.c_double,  # etol
            ctypes.c_double,  # gtol
            ctypes.c_double,  # omega_x
            ctypes.c_double,  # omega_lo
            ctypes.c_double,  # omega_hi
            ctypes.c_double,  # a_sr
            ctypes.c_double,  # alpha_mr
            ctypes.c_double,  # c_s
            ctypes.c_double,  # vtau_floor
            ctypes.c_int,     # nomega
            ctypes.c_double,  # pcut_sigma
            ctypes.c_int,     # n_mu
            ctypes.c_int,     # use_isdf_pi
            ctypes.c_int,     # flags
            ctypes.c_int,     # n_fixed_idx
            ctypes.c_void_p,  # fixed_idx
            ctypes.c_void_p,  # out_idx_buf
            ctypes.c_int,     # out_idx_cap
            ctypes.c_void_p,  # values[37]
            ctypes.c_void_p,  # counts[14]
        ]
        L.ldft_system_tenxc_v7_fixed_isdf.restype = ctypes.c_int
    if hasattr(L, "ldft_test_v7_ueg"):
        L.ldft_test_v7_ueg.argtypes = [
            ctypes.c_int,     # n
            ctypes.c_void_p,  # ra
            ctypes.c_void_p,  # rb
            ctypes.c_void_p,  # sig_tot
            ctypes.c_void_p,  # tau_tot
            ctypes.c_double,  # omega_lo
            ctypes.c_int,     # mr_mode
            ctypes.c_double,  # omega_hi
            ctypes.c_double,  # alpha_mr
            ctypes.c_void_p,  # out_g_lr
            ctypes.c_void_p,  # out_f_ueg
            ctypes.c_void_p,  # out_ec_mr
            ctypes.c_void_p,  # out_ec
            ctypes.c_void_p,  # out_va
            ctypes.c_void_p,  # out_vb
            ctypes.c_void_p,  # out_vs
            ctypes.c_void_p,  # out_vt
        ]
        L.ldft_test_v7_ueg.restype = ctypes.c_int
    if hasattr(L, "ldft_system_tenxc_v7_derivatives"):
        L.ldft_system_tenxc_v7_derivatives.argtypes = [
            ctypes.c_void_p,  # s
            ctypes.c_int,     # sex_mode
            ctypes.c_int,     # lr_mode
            ctypes.c_int,     # mr_mode
            ctypes.c_int,     # rse_mode
            ctypes.c_int,     # ncore
            ctypes.c_int,     # max_sex_iter
            ctypes.c_double,  # etol
            ctypes.c_double,  # gtol
            ctypes.c_double,  # omega_x
            ctypes.c_double,  # omega_lo
            ctypes.c_double,  # omega_hi
            ctypes.c_double,  # a_sr
            ctypes.c_double,  # alpha_mr
            ctypes.c_double,  # c_s
            ctypes.c_double,  # vtau_floor
            ctypes.c_int,     # nomega
            ctypes.c_double,  # pcut_sigma
            ctypes.c_int,     # n_mu
            ctypes.c_int,     # use_isdf_pi
            ctypes.c_int,     # flags
            ctypes.c_int,     # want_forces
            ctypes.c_int,     # want_stress
            ctypes.c_double,  # cg_tol
            ctypes.c_int,     # max_cg_iter
            ctypes.c_void_p,  # values[37]
            ctypes.c_void_p,  # counts[14]
            ctypes.c_void_p,  # forces_out[natoms * 3]
            ctypes.c_void_p,  # stress_out[9]
            ctypes.c_void_p,  # diag_out[4]
        ]
        L.ldft_system_tenxc_v7_derivatives.restype = ctypes.c_int
    if hasattr(L, "ldft_system_tenxc_v7_derivatives_fixed_isdf"):
        L.ldft_system_tenxc_v7_derivatives_fixed_isdf.argtypes = [
            ctypes.c_void_p,  # s
            ctypes.c_int,     # sex_mode
            ctypes.c_int,     # lr_mode
            ctypes.c_int,     # mr_mode
            ctypes.c_int,     # rse_mode
            ctypes.c_int,     # ncore
            ctypes.c_int,     # max_sex_iter
            ctypes.c_double,  # etol
            ctypes.c_double,  # gtol
            ctypes.c_double,  # omega_x
            ctypes.c_double,  # omega_lo
            ctypes.c_double,  # omega_hi
            ctypes.c_double,  # a_sr
            ctypes.c_double,  # alpha_mr
            ctypes.c_double,  # c_s
            ctypes.c_double,  # vtau_floor
            ctypes.c_int,     # nomega
            ctypes.c_double,  # pcut_sigma
            ctypes.c_int,     # n_mu
            ctypes.c_int,     # use_isdf_pi
            ctypes.c_int,     # flags
            ctypes.c_int,     # n_fixed_idx
            ctypes.c_void_p,  # fixed_idx
            ctypes.c_void_p,  # out_idx_buf
            ctypes.c_int,     # out_idx_cap
            ctypes.c_int,     # want_forces
            ctypes.c_int,     # want_stress
            ctypes.c_double,  # cg_tol
            ctypes.c_int,     # max_cg_iter
            ctypes.c_void_p,  # values[37]
            ctypes.c_void_p,  # counts[14]
            ctypes.c_void_p,  # forces_out[natoms * 3]
            ctypes.c_void_p,  # stress_out[9]
            ctypes.c_void_p,  # diag_out[4]
        ]
        L.ldft_system_tenxc_v7_derivatives_fixed_isdf.restype = ctypes.c_int
    _V7_CONFIGURED = True
    return L


def _validate_nonneg_int(name: str, v: Any) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or not 0 <= int(v) <= np.iinfo(np.intc).max:
        raise ValueError(f"{name} must fit a nonnegative C integer, got {v!r}")
    return int(v)


def periodic_tenxc_v7(
    sys_obj,
    *,
    sex_mode: str = "1shot",
    lr_mode: str = "full_pgg",
    mr_mode: str = "none",
    rse_mode: str = "resum",
    ncore: int = 0,
    max_sex_iter: int | None = None,
    etol: float = 1.0e-7,
    gtol: float = 1.0e-5,
    omega_x: float = 0.40,
    omega_lo: float = 0.45,
    omega_hi: float = 2.20,
    a_sr: float = 0.0,
    alpha_mr: float = 1.0,
    c_s: float = 1.0,
    vtau_floor: float = -0.9,
    nomega: int = 16,
    pcut_sigma: float = 9.0,
    n_mu: int = 0,
    use_isdf_pi: str | bool | None = "auto",
    include_head_wings: bool = True,
    include_exx_velocity: bool = False,
    include_exx_quadrupole: bool = True,
    polish_bands: bool = False,
    fixed_isdf_idx: Any = None,
) -> dict[str, Any]:
    """Evaluate native GPU Periodic Plane-Wave TenXC v7.1 on a converged ``System`` (Ha/cell).

    Default configuration (v8 periodic winner):
      - ``sex_mode="1shot"`` (``W_0 = W[r2SCAN]`` at ``omega_x=0.40``, ``a_sr=0.0``, zero outer DDH loop)
      - ``lr_mode="full_pgg"`` (zero-parameter Bloch-ISDF Full-PGG Dyson at ``omega_lo=0.45``,
        neutral-X rALDA floor ``max(x, 0)`` in both ``nspin=1`` and ``nspin=2``, q=0 ISDF G=0 projection)
      - ``mr_mode="none"`` (pure LR-only; set ``mr_mode="ring"`` or use ``periodic_tenxc_v7_tm`` for 3d TM solids)
      - ``rse_mode="resum"`` (exact resummed metallic ``rSE(inf)`` via von Neumann trace inequality)
      - ``include_exx_quadrupole=True`` (analytical O(1/V_super) LR-EXX quadrupole finite-size correction)

    Other ``lr_mode`` options: ``"pgg_ueg"`` (exact-FFT Iso-PGG + UEG(c_s=1.0)), ``"iso_pgg"``, ``"drpa"``.
    Other ``sex_mode`` options: ``"frozen"`` (parent r2SCAN orbitals), ``"scf"`` (iterated SEX subspace SCF).
    """
    if sex_mode not in _SEX_MODE_MAP:
        raise ValueError(f"sex_mode must be one of {sorted(_SEX_MODE_MAP)}, got {sex_mode!r}")
    if lr_mode not in _LR_MODE_MAP:
        raise ValueError(f"lr_mode must be one of {sorted(_LR_MODE_MAP)}, got {lr_mode!r}")
    if mr_mode not in _MR_MODE_MAP:
        raise ValueError(
            f"mr_mode must be one of {sorted(_MR_MODE_MAP)} "
            "(unresummed sigma^2 OS-MP2_diff is intentionally excluded from periodic solids), "
            f"got {mr_mode!r}"
        )
    if rse_mode not in _RSE_MODE_MAP:
        raise ValueError(f"rse_mode must be one of {sorted(_RSE_MODE_MAP)}, got {rse_mode!r}")

    sex_code = _SEX_MODE_MAP[sex_mode]
    lr_code = _LR_MODE_MAP[lr_mode]
    mr_code = _MR_MODE_MAP[mr_mode]
    rse_code = _RSE_MODE_MAP[rse_mode]

    if max_sex_iter is None:
        max_sex_iter = 0 if sex_code == 0 else (1 if sex_code == 1 else 5)
    ncore_i = _validate_nonneg_int("ncore", ncore)
    max_iter_i = _validate_nonneg_int("max_sex_iter", max_sex_iter)
    nomega_i = _validate_nonneg_int("nomega", nomega)
    nmu_i = _validate_nonneg_int("n_mu", n_mu)
    if nomega_i < 4:
        raise ValueError(f"nomega must be >= 4, got {nomega_i}")

    if use_isdf_pi is None or use_isdf_pi == "auto":
        isdf_pi_code = -1
    elif isinstance(use_isdf_pi, bool):
        isdf_pi_code = 1 if use_isdf_pi else 0
    elif isinstance(use_isdf_pi, str) and use_isdf_pi in _ISDF_PI_MAP:
        isdf_pi_code = _ISDF_PI_MAP[use_isdf_pi]
    else:
        raise ValueError(f"use_isdf_pi must be 'auto', 'fft', 'isdf', bool, or None; got {use_isdf_pi!r}")

    flags = (
        (1 if include_head_wings else 0)
        | (2 if include_exx_velocity else 0)
        | (4 if include_exx_quadrupole else 0)
        | (8 if polish_bands else 0)
    )

    values = np.empty(len(_VALUE_NAMES), dtype=np.float64)
    counts = np.empty(len(_COUNT_NAMES), dtype=np.intc)
    fixed_arr = None
    if fixed_isdf_idx is not None:
        fixed_arr = np.ascontiguousarray(fixed_isdf_idx, dtype=np.intc)
        if fixed_arr.ndim != 1 or fixed_arr.size == 0:
            raise ValueError("fixed_isdf_idx must be a non-empty 1D integer sequence")
    out_idx_cap = max(4096, nmu_i, int(fixed_arr.size) if fixed_arr is not None else 0)
    out_idx_buf = np.empty(out_idx_cap, dtype=np.intc)

    L = _ensure_v7_bindings()
    if hasattr(L, "ldft_system_tenxc_v7_fixed_isdf"):
        check(
            L.ldft_system_tenxc_v7_fixed_isdf(
                sys_obj._h,
                sex_code,
                lr_code,
                mr_code,
                rse_code,
                ncore_i,
                max_iter_i,
                ctypes.c_double(etol),
                ctypes.c_double(gtol),
                ctypes.c_double(omega_x),
                ctypes.c_double(omega_lo),
                ctypes.c_double(omega_hi),
                ctypes.c_double(a_sr),
                ctypes.c_double(alpha_mr),
                ctypes.c_double(c_s),
                ctypes.c_double(vtau_floor),
                nomega_i,
                ctypes.c_double(pcut_sigma),
                nmu_i,
                isdf_pi_code,
                flags,
                int(fixed_arr.size) if fixed_arr is not None else 0,
                ptr(fixed_arr) if fixed_arr is not None else ctypes.c_void_p(0),
                ptr(out_idx_buf),
                out_idx_cap,
                ptr(values),
                ptr(counts),
            )
        )
    else:
        if fixed_arr is not None:
            raise RuntimeError("Loaded libloupdft lacks ldft_system_tenxc_v7_fixed_isdf")
        check(
            L.ldft_system_tenxc_v7(
                sys_obj._h,
                sex_code,
                lr_code,
                mr_code,
                rse_code,
                ncore_i,
                max_iter_i,
                ctypes.c_double(etol),
                ctypes.c_double(gtol),
                ctypes.c_double(omega_x),
                ctypes.c_double(omega_lo),
                ctypes.c_double(omega_hi),
                ctypes.c_double(a_sr),
                ctypes.c_double(alpha_mr),
                ctypes.c_double(c_s),
                ctypes.c_double(vtau_floor),
                nomega_i,
                ctypes.c_double(pcut_sigma),
                nmu_i,
                isdf_pi_code,
                flags,
                ptr(values),
                ptr(counts),
            )
        )

    out: dict[str, Any] = {
        **dict(zip(_VALUE_NAMES, values.tolist())),
        **dict(zip(_COUNT_NAMES, counts.tolist())),
    }
    out["eps_inf_rpa"] = (out.pop("eps_inf_rpa_x"), out.pop("eps_inf_rpa_y"), out.pop("eps_inf_rpa_z"))
    out["eps_inf_px"] = (out.pop("eps_inf_px_x"), out.pop("eps_inf_px_y"), out.pop("eps_inf_px_z"))
    out["omega_p2"] = (out.pop("omega_p2_x"), out.pop("omega_p2_y"), out.pop("omega_p2_z"))
    flags_used = out["flags_used"]
    parent_converged = bool(flags_used & 4)
    status_code = int(out.pop("sex_status_code"))
    stop_code = int(out.pop("sex_stop_reason_code"))
    rank_code = int(out.pop("isdf_rank_status_code"))
    sex_status = _SEX_STATUS_NAMES.get(status_code, f"unknown({status_code})")
    sex_stop_reason = _SEX_STOP_REASON_NAMES.get(stop_code, f"unknown({stop_code})")
    sex_converged: bool | None = None if sex_code != 2 else (status_code == 2)
    out["is_metal"] = bool(flags_used & 1)
    out["used_isdf_pi"] = bool(flags_used & 2)
    out["parent_converged"] = parent_converged
    out["sex_status"] = sex_status
    out["sex_converged"] = sex_converged
    out["sex_stop_reason"] = sex_stop_reason
    out["sex_iters"] = out["sex_iterations"]
    out["isdf_rank_status"] = _ISDF_RANK_STATUS_NAMES.get(rank_code, f"unknown({rank_code})")
    out["sex_mode"] = sex_mode
    out["lr_mode"] = lr_mode
    out["mr_mode"] = mr_mode
    out["rse_mode"] = rse_mode
    out["omega_x"] = float(omega_x)
    out["omega_lo"] = float(omega_lo)
    out["omega_hi"] = float(omega_hi)
    out["a_sr"] = float(a_sr)
    out["alpha_mr"] = float(alpha_mr)
    out["converged"] = bool(parent_converged and (sex_converged is not False))
    n_mu_out = int(out["n_mu"])
    if n_mu_out > 0 and n_mu_out <= out_idx_cap and hasattr(L, "ldft_system_tenxc_v7_fixed_isdf"):
        out["isdf_idx"] = out_idx_buf[:n_mu_out].copy()
    return out


def periodic_tenxc_v7_tm(
    sys_obj,
    *,
    omega_hi: float = 2.20,
    alpha_mr: float = 1.0,
    **kwargs,
) -> dict[str, Any]:
    """Periodic TenXC v7.1-TM preset: SEX-1shot + Full-PGG(omega_lo=0.45) + MR-OS-Ring(omega_hi=2.20, alpha=1.0).

    Designed for 3d cathodes (LiCoO2 ~ 4.03-4.08 V), itinerant 3d metals (Fe/Ni), and 3d coordination polymers.
    Strictly O(N_k N_mu^3), zero sigma^2 parameter, exact 1-e zero and exact closed-shell RKS==UKS parity.
    """
    kwargs.setdefault("mr_mode", "ring")
    return periodic_tenxc_v7(sys_obj, omega_hi=omega_hi, alpha_mr=alpha_mr, **kwargs)


def periodic_tenxc_v7_derivatives(
    sys_obj,
    *,
    sex_mode: str = "frozen",
    lr_mode: str = "pgg_ueg",
    mr_mode: str = "none",
    rse_mode: str = "resum",
    ncore: int = 0,
    max_sex_iter: int | None = None,
    etol: float = 1.0e-7,
    gtol: float = 1.0e-5,
    omega_x: float = 0.40,
    omega_lo: float = 0.45,
    omega_hi: float = 2.20,
    a_sr: float = 0.0,
    alpha_mr: float = 1.0,
    c_s: float = 1.0,
    vtau_floor: float = -0.9,
    nomega: int = 16,
    pcut_sigma: float = 9.0,
    n_mu: int = 0,
    use_isdf_pi: str | bool | None = "fft",
    include_head_wings: bool = True,
    include_exx_velocity: bool = False,
    include_exx_quadrupole: bool = True,
    want_forces: bool = True,
    want_stress: bool = True,
    cg_tol: float = 1.0e-11,
    max_cg_iter: int = 200,
    fixed_isdf_idx: Any = None,
) -> dict[str, Any]:
    """Exact analytic nuclear forces (Ha/Bohr) and Cauchy stress (Ha/Bohr^3) for Periodic TenXC v7.

    Scope (PLAN.md §5.5): closed-shell insulating periodic cells (``nspin=1``, ``smearing="none"``,
    ``symmetry=False``, norm-conserving reciprocal projectors, pure FP64), ``sex_mode="frozen"``,
    ``mr_mode="none"``, ``lr_mode in {"drpa", "pgg_ueg", "iso_pgg"}``, ``rse_mode in {"resum", "pt2"}``,
    optional ``q->0`` head/wings and LR-EXX quadrupole, and any norm-conserving parent XC (LDA/PBE/r2SCAN,
    with or without NLCC).
    """
    if sex_mode not in _SEX_MODE_MAP:
        raise ValueError(f"sex_mode must be one of {sorted(_SEX_MODE_MAP)}, got {sex_mode!r}")
    if lr_mode not in _LR_MODE_MAP:
        raise ValueError(f"lr_mode must be one of {sorted(_LR_MODE_MAP)}, got {lr_mode!r}")
    if mr_mode not in _MR_MODE_MAP:
        raise ValueError(f"mr_mode must be one of {sorted(_MR_MODE_MAP)}, got {mr_mode!r}")
    if rse_mode not in _RSE_MODE_MAP:
        raise ValueError(f"rse_mode must be one of {sorted(_RSE_MODE_MAP)}, got {rse_mode!r}")

    sex_code = _SEX_MODE_MAP[sex_mode]
    lr_code = _LR_MODE_MAP[lr_mode]
    mr_code = _MR_MODE_MAP[mr_mode]
    rse_code = _RSE_MODE_MAP[rse_mode]
    if max_sex_iter is None:
        max_sex_iter = 0 if sex_code == 0 else (1 if sex_code == 1 else 5)
    ncore_i = _validate_nonneg_int("ncore", ncore)
    max_iter_i = _validate_nonneg_int("max_sex_iter", max_sex_iter)
    nomega_i = _validate_nonneg_int("nomega", nomega)
    nmu_i = _validate_nonneg_int("n_mu", n_mu)
    if nomega_i < 4:
        raise ValueError(f"nomega must be >= 4, got {nomega_i}")

    if use_isdf_pi is None or use_isdf_pi == "auto":
        isdf_pi_code = -1
    elif isinstance(use_isdf_pi, bool):
        isdf_pi_code = 1 if use_isdf_pi else 0
    elif isinstance(use_isdf_pi, str) and use_isdf_pi in _ISDF_PI_MAP:
        isdf_pi_code = _ISDF_PI_MAP[use_isdf_pi]
    else:
        raise ValueError(f"use_isdf_pi must be 'auto', 'fft', 'isdf', bool, or None; got {use_isdf_pi!r}")

    flags = (
        (1 if include_head_wings else 0)
        | (2 if include_exx_velocity else 0)
        | (4 if include_exx_quadrupole else 0)
    )

    nat = len(sys_obj.atom_species)
    values = np.empty(len(_VALUE_NAMES), dtype=np.float64)
    counts = np.empty(len(_COUNT_NAMES), dtype=np.intc)
    forces = np.empty((nat, 3), dtype=np.float64) if want_forces else None
    stress = np.empty((3, 3), dtype=np.float64) if want_stress else None
    diag = np.empty(4, dtype=np.float64)
    fixed_arr = None
    if fixed_isdf_idx is not None:
        fixed_arr = np.ascontiguousarray(fixed_isdf_idx, dtype=np.intc)
        if fixed_arr.ndim != 1 or fixed_arr.size == 0:
            raise ValueError("fixed_isdf_idx must be a non-empty 1D integer sequence")
    out_idx_cap = max(4096, nmu_i, int(fixed_arr.size) if fixed_arr is not None else 0)
    out_idx_buf = np.empty(out_idx_cap, dtype=np.intc)

    L = _ensure_v7_bindings()
    if hasattr(L, "ldft_system_tenxc_v7_derivatives_fixed_isdf"):
        check(
            L.ldft_system_tenxc_v7_derivatives_fixed_isdf(
                sys_obj._h,
                sex_code,
                lr_code,
                mr_code,
                rse_code,
                ncore_i,
                max_iter_i,
                ctypes.c_double(etol),
                ctypes.c_double(gtol),
                ctypes.c_double(omega_x),
                ctypes.c_double(omega_lo),
                ctypes.c_double(omega_hi),
                ctypes.c_double(a_sr),
                ctypes.c_double(alpha_mr),
                ctypes.c_double(c_s),
                ctypes.c_double(vtau_floor),
                nomega_i,
                ctypes.c_double(pcut_sigma),
                nmu_i,
                isdf_pi_code,
                flags,
                int(fixed_arr.size) if fixed_arr is not None else 0,
                ptr(fixed_arr) if fixed_arr is not None else ctypes.c_void_p(0),
                ptr(out_idx_buf),
                out_idx_cap,
                int(bool(want_forces)),
                int(bool(want_stress)),
                ctypes.c_double(cg_tol),
                int(max_cg_iter),
                ptr(values),
                ptr(counts),
                ptr(forces) if forces is not None else ctypes.c_void_p(0),
                ptr(stress) if stress is not None else ctypes.c_void_p(0),
                ptr(diag),
            )
        )
    else:
        if fixed_arr is not None:
            raise RuntimeError("Loaded libloupdft lacks ldft_system_tenxc_v7_derivatives_fixed_isdf")
        check(
            L.ldft_system_tenxc_v7_derivatives(
                sys_obj._h,
                sex_code,
                lr_code,
                mr_code,
                rse_code,
                ncore_i,
                max_iter_i,
                ctypes.c_double(etol),
                ctypes.c_double(gtol),
                ctypes.c_double(omega_x),
                ctypes.c_double(omega_lo),
                ctypes.c_double(omega_hi),
                ctypes.c_double(a_sr),
                ctypes.c_double(alpha_mr),
                ctypes.c_double(c_s),
                ctypes.c_double(vtau_floor),
                nomega_i,
                ctypes.c_double(pcut_sigma),
                nmu_i,
                isdf_pi_code,
                flags,
                int(bool(want_forces)),
                int(bool(want_stress)),
                ctypes.c_double(cg_tol),
                int(max_cg_iter),
                ptr(values),
                ptr(counts),
                ptr(forces) if forces is not None else ctypes.c_void_p(0),
                ptr(stress) if stress is not None else ctypes.c_void_p(0),
                ptr(diag),
            )
        )

    out: dict[str, Any] = {
        **dict(zip(_VALUE_NAMES, values.tolist())),
        **dict(zip(_COUNT_NAMES, counts.tolist())),
    }
    out["eps_inf_rpa"] = (out.pop("eps_inf_rpa_x"), out.pop("eps_inf_rpa_y"), out.pop("eps_inf_rpa_z"))
    out["eps_inf_px"] = (out.pop("eps_inf_px_x"), out.pop("eps_inf_px_y"), out.pop("eps_inf_px_z"))
    out["omega_p2"] = (out.pop("omega_p2_x"), out.pop("omega_p2_y"), out.pop("omega_p2_z"))
    flags_used = out["flags_used"]
    parent_converged = bool(flags_used & 4)
    status_code = int(out.pop("sex_status_code"))
    stop_code = int(out.pop("sex_stop_reason_code"))
    rank_code = int(out.pop("isdf_rank_status_code"))
    out["is_metal"] = bool(flags_used & 1)
    out["used_isdf_pi"] = bool(flags_used & 2)
    out["parent_converged"] = parent_converged
    out["sex_status"] = _SEX_STATUS_NAMES.get(status_code, f"unknown({status_code})")
    out["sex_converged"] = None if sex_code != 2 else (status_code == 2)
    out["sex_stop_reason"] = _SEX_STOP_REASON_NAMES.get(stop_code, f"unknown({stop_code})")
    out["sex_iters"] = out["sex_iterations"]
    out["isdf_rank_status"] = _ISDF_RANK_STATUS_NAMES.get(rank_code, f"unknown({rank_code})")
    out["sex_mode"] = sex_mode
    out["lr_mode"] = lr_mode
    out["mr_mode"] = mr_mode
    out["rse_mode"] = rse_mode
    out["omega_x"] = float(omega_x)
    out["omega_lo"] = float(omega_lo)
    out["omega_hi"] = float(omega_hi)
    out["a_sr"] = float(a_sr)
    out["alpha_mr"] = float(alpha_mr)
    out["converged"] = bool(parent_converged and (out["sex_converged"] is not False))
    if forces is not None:
        out["forces"] = forces
    if stress is not None:
        out["stress"] = stress
    out["sternheimer_iters"] = int(round(diag[0]))
    out["sternheimer_res"] = float(diag[1])
    out["dfpt_iters"] = int(round(diag[2]))
    out["dfpt_res"] = float(diag[3])
    n_mu_out = int(out["n_mu"])
    if n_mu_out > 0 and n_mu_out <= out_idx_cap and hasattr(L, "ldft_system_tenxc_v7_derivatives_fixed_isdf"):
        out["isdf_idx"] = out_idx_buf[:n_mu_out].copy()
    return out


def _eval_v7_ueg_cpp(
    ra: np.ndarray,
    rb: np.ndarray,
    sig_tot: np.ndarray,
    tau_tot: np.ndarray,
    *,
    omega_lo: float = 0.45,
    mr_mode: int = 0,
    omega_hi: float = 2.20,
    alpha_mr: float = 1.0,
) -> dict[str, np.ndarray]:
    """Direct binding to ldft_test_v7_ueg for pointwise UEG & SR-r2SCAN_c derivative verification."""
    L = _ensure_v7_bindings()
    ra_a = np.ascontiguousarray(ra, dtype=np.float64)
    rb_a = np.ascontiguousarray(rb, dtype=np.float64)
    sig_a = np.ascontiguousarray(sig_tot, dtype=np.float64)
    tau_a = np.ascontiguousarray(tau_tot, dtype=np.float64)
    n = int(ra_a.size)
    outs = {k: np.empty(n, dtype=np.float64) for k in ("g_lr", "f_ueg", "ec_mr", "ec", "va", "vb", "vs", "vt")}
    check(
        L.ldft_test_v7_ueg(
            n,
            ptr(ra_a),
            ptr(rb_a),
            ptr(sig_a),
            ptr(tau_a),
            ctypes.c_double(omega_lo),
            int(mr_mode),
            ctypes.c_double(omega_hi),
            ctypes.c_double(alpha_mr),
            ptr(outs["g_lr"]),
            ptr(outs["f_ueg"]),
            ptr(outs["ec_mr"]),
            ptr(outs["ec"]),
            ptr(outs["va"]),
            ptr(outs["vb"]),
            ptr(outs["vs"]),
            ptr(outs["vt"]),
        )
    )
    return outs
