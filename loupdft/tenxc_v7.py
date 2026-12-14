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
"""

from __future__ import annotations

import ctypes
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._lib import lib as _raw_lib
from .gto import DensityFit, _opt_ptr, _ptr
from .tenxc import imaginary_freq_quadrature, num_core_orbitals, prune_auxmol_lr


def _bind_v7_api(c_lib):
    """Idempotently register ctypes signatures for the TenXC v7 C API."""
    if getattr(c_lib, "_ldft_v7_api_bound", False):
        return c_lib
    vp, ci, cd = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
    dp = ctypes.POINTER(ctypes.c_double)
    sigs = {
        "ldft_gto_vxc_v7": ([vp, cd, cd, cd, cd, cd, cd, dp, dp, ci, dp, dp, dp], ci),
        "ldft_gto_vxc_uks_v7": ([vp, cd, cd, cd, cd, cd, cd, dp, dp, ci, dp, dp, ci, dp, dp, dp, dp], ci),
        "ldft_gto_vxc_giao_v7": ([vp, cd, cd, cd, cd, cd, cd, dp, dp, ci, dp], ci),
        "ldft_gto_vxc_giao_uks_v7": ([vp, cd, cd, cd, cd, cd, cd, dp, ci, dp, ci, dp, dp], ci),
        "ldft_gto_v7_corr": ([vp, dp, ci, ci, dp, ci, dp, dp, dp, ci, cd, cd, cd, dp, dp, ci, ci, dp, dp], ci),
        "ldft_gto_v7_corr_uks": (
            [vp, dp, ci, ci, dp, ci, dp, dp, dp, ci, ci, dp, ci, dp, dp, dp, ci, cd, cd, cd, dp, dp, ci, ci, dp, dp],
            ci,
        ),
    }
    for name, (argtypes, restype) in sigs.items():
        fn = getattr(c_lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
    c_lib._ldft_v7_api_bound = True
    return c_lib


def _check_v7(rc: int, c_lib, where: str) -> None:
    if rc != 0:
        msg = c_lib.ldft_last_error()
        text = msg.decode("utf-8", errors="replace") if msg else f"error code {rc}"
        raise RuntimeError(f"{where} failed ({rc}): {text}")


def _build_becke_grid(mol, level: int) -> np.ndarray:
    """Build PySCF Becke grid packed as C-contiguous (npoints, 4) float64 [x, y, z, w] (signed weights!)."""
    from pyscf import dft

    grids = dft.gen_grid.Grids(mol)
    grids.level = int(level)
    grids.build()
    pts = np.empty((grids.weights.size, 4), dtype=np.float64)
    pts[:, :3] = grids.coords
    pts[:, 3] = grids.weights
    return np.ascontiguousarray(pts, dtype=np.float64)


def _vxc_v7_rks(fit: DensityFit, x_col: np.ndarray, *, x_scale: float, c_scale: float, omega_x: float,
                omega_lo: float, omega_hi: float, c_mr_os: float):
    c_lib = _bind_v7_api(_raw_lib())
    n = fit.nao
    xc = np.asfortranarray(x_col, dtype=np.float64)
    ncol = xc.shape[1]
    v = np.empty((n, n), dtype=np.float64, order="F")
    exc = ctypes.c_double(0.0)
    nelec = ctypes.c_double(0.0)
    rc = c_lib.ldft_gto_vxc_v7(
        fit._h,
        float(x_scale),
        float(c_scale),
        float(omega_x),
        float(omega_lo),
        float(omega_hi),
        float(c_mr_os),
        _ptr(xc),
        _ptr(xc),
        int(ncol),
        _ptr(v),
        ctypes.byref(exc),
        ctypes.byref(nelec),
    )
    _check_v7(rc, c_lib, "ldft_gto_vxc_v7")
    return 0.5 * (v + v.T), float(exc.value), float(nelec.value)


def _vxc_v7_uks(fit: DensityFit, xa_col: np.ndarray, xb_col: np.ndarray, *, x_scale: float, c_scale: float,
                omega_x: float, omega_lo: float, omega_hi: float, c_mr_os: float):
    c_lib = _bind_v7_api(_raw_lib())
    n = fit.nao
    xa = np.asfortranarray(xa_col, dtype=np.float64)
    xb = np.asfortranarray(xb_col, dtype=np.float64)
    va = np.empty((n, n), dtype=np.float64, order="F")
    vb = np.empty((n, n), dtype=np.float64, order="F")
    exc = ctypes.c_double(0.0)
    nelec = ctypes.c_double(0.0)
    rc = c_lib.ldft_gto_vxc_uks_v7(
        fit._h,
        float(x_scale),
        float(c_scale),
        float(omega_x),
        float(omega_lo),
        float(omega_hi),
        float(c_mr_os),
        _opt_ptr(xa),
        _opt_ptr(xa),
        int(xa.shape[1]),
        _opt_ptr(xb),
        _opt_ptr(xb),
        int(xb.shape[1]),
        _ptr(va),
        _ptr(vb),
        ctypes.byref(exc),
        ctypes.byref(nelec),
    )
    _check_v7(rc, c_lib, "ldft_gto_vxc_uks_v7")
    return 0.5 * (va + va.T), 0.5 * (vb + vb.T), float(exc.value), float(nelec.value)


def _v7_corr_rks(fit_j: DensityFit, co_full: np.ndarray, ncore: int, cv: np.ndarray, eps_o_act: np.ndarray,
                 eps_v: np.ndarray, pts: np.ndarray, omega_lo: float, omega_hi: float, sigma2: float,
                 omegas: np.ndarray, weights: np.ndarray, ozaki_slices: int = -1):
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
    rc = c_lib.ldft_gto_v7_corr(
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
        _ptr(out_e),
        _ptr(out_t),
    )
    _check_v7(rc, c_lib, "ldft_gto_v7_corr")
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


def _v7_corr_uks(fit_j: DensityFit, co_a_full: np.ndarray, ncore_a: int, cv_a: np.ndarray, eps_oa_act: np.ndarray,
                 eps_va: np.ndarray, co_b_full: np.ndarray, ncore_b: int, cv_b: np.ndarray, eps_ob_act: np.ndarray,
                 eps_vb: np.ndarray, pts: np.ndarray, omega_lo: float, omega_hi: float, sigma2: float,
                 omegas: np.ndarray, weights: np.ndarray, ozaki_slices: int = -1):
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
    rc = c_lib.ldft_gto_v7_corr_uks(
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
        _ptr(out_e),
        _ptr(out_t),
    )
    _check_v7(rc, c_lib, "ldft_gto_v7_corr_uks")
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
        omega_hi: float = 1.50,
        c_mr_os: float = 0.65,
        sigma2: float = 4.0,
        auxbasis: str | None = None,
        grid_level: int = 3,
        dyson_grid_level: int = 1,
        nomega: int = 20,
        frozen_core: bool = True,
        lr_compress: float = 1e-6,
        conv_tol: float = 1e-8,
        max_cycle: int = 80,
        level_shift: float = 0.0,
        ozaki_slices: int = -1,
        unrestricted: bool | None = None,
    ):
        self.mol = mol
        self.a_sr = float(a_sr)
        self.omega_x = float(omega_x)
        self.omega_lo = float(omega_lo)
        self.omega_hi = float(omega_hi)
        self.c_mr_os = float(c_mr_os)
        self.sigma2 = float(sigma2)
        self.auxbasis = auxbasis
        self.grid_level = int(grid_level)
        self.dyson_grid_level = int(dyson_grid_level)
        self.nomega = int(nomega)
        self.frozen_core = bool(frozen_core)
        self.lr_compress = float(lr_compress)
        self.conv_tol = float(conv_tol)
        self.max_cycle = int(max_cycle)
        self.level_shift = float(level_shift)
        self.ozaki_slices = int(ozaki_slices)
        self.unrestricted = (mol.spin != 0) if unrestricted is None else bool(unrestricted)

        self.fit_j: DensityFit | None = None
        self.fit_x: DensityFit | None = None
        self._dyson_pts: np.ndarray | None = None
        self._hcore: np.ndarray | None = None
        self._ovlp: np.ndarray | None = None
        self._enuc: float = 0.0
        self.result: TenXCV7Result | None = None

    def close(self):
        if self.fit_x is not None:
            try:
                self.fit_x.close()
            except Exception:
                pass
            self.fit_x = None
        if self.fit_j is not None:
            try:
                self.fit_j.close()
            except Exception:
                pass
            self.fit_j = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def build(self):
        from pyscf import df as pyscf_df

        t0 = time.perf_counter()
        auxb = self.auxbasis or pyscf_df.make_auxbasis(self.mol, mp2fit=True)
        auxmol = pyscf_df.make_auxmol(self.mol, auxbasis=auxb)
        self.fit_j = DensityFit(self.mol, auxmol, fit_method="dense", omega=0.0, _require_stored=True)

        auxmol_x = prune_auxmol_lr(auxmol, self.omega_x, thr=self.lr_compress) if self.lr_compress > 0.0 else auxmol
        self.fit_x = DensityFit(
            self.mol,
            auxmol_x,
            fit_method="dense",
            omega=self.omega_x,
            grid_gib=0.0,
            compress=self.lr_compress,
            _require_stored=True,
        )

        scf_pts = _build_becke_grid(self.mol, self.grid_level)
        self.fit_j.set_grid(scf_pts[:, :3], scf_pts[:, 3])
        self._dyson_pts = _build_becke_grid(self.mol, self.dyson_grid_level)

        self._ovlp = np.asarray(self.mol.intor("int1e_ovlp"), dtype=np.float64)
        self._hcore = np.asarray(self.mol.intor("int1e_kin") + self.mol.intor("int1e_nuc"), dtype=np.float64)
        if self.mol.has_ecp():
            self._hcore = self._hcore + np.asarray(self.mol.intor("ECPscalar"), dtype=np.float64)
        self._enuc = float(self.mol.energy_nuc())
        self._t_build = time.perf_counter() - t0
        return self

    def _eigh(self, f: np.ndarray):
        from scipy.linalg import eigh

        e, c = eigh(0.5 * (f + f.T), self._ovlp)
        return np.asarray(e, dtype=np.float64), np.asarray(c, dtype=np.float64)

    def _run_scf_rks(self):
        from pyscf import scf as pyscf_scf
        from pyscf.scf.diis import CDIIS

        nocc = self.mol.nelectron // 2
        dm0 = pyscf_scf.hf.init_guess_by_minao(self.mol)
        cdiis = CDIIS()
        e_prev = 0.0
        f_prev = None
        converged = False
        e_xc = 0.0
        n_iter = 0

        j0 = self.fit_j.get_j(dm0)
        k0 = self.fit_j.get_k(dm0)
        eps, c = self._eigh(self._hcore + j0 - 0.25 * k0)

        for it in range(1, self.max_cycle + 1):
            n_iter = it
            co = c[:, :nocc]
            dm = 2.0 * (co @ co.T)
            j_mat = self.fit_j.get_j(dm)
            k_full = self.fit_j.get_k_factors(co)
            k_lr = self.fit_x.get_k_factors(co)
            k_eff = self.a_sr * k_full + (1.0 - self.a_sr) * k_lr

            vxc, e_xc, _ = _vxc_v7_rks(
                self.fit_j,
                np.sqrt(2.0) * co,
                x_scale=1.0 - self.a_sr,
                c_scale=1.0,
                omega_x=self.omega_x,
                omega_lo=self.omega_lo,
                omega_hi=self.omega_hi,
                c_mr_os=self.c_mr_os,
            )
            f = self._hcore + j_mat - k_eff + vxc
            e_scf = (
                self._enuc
                + float(np.sum(dm * self._hcore))
                + 0.5 * float(np.sum(dm * j_mat))
                - 0.5 * float(np.sum(dm * k_eff))
                + e_xc
            )
            grad = f @ dm @ self._ovlp - self._ovlp @ dm @ f
            gmax = float(np.max(np.abs(grad)))
            if it > 1 and abs(e_scf - e_prev) < self.conv_tol and gmax < max(1e-5, 100.0 * self.conv_tol):
                converged = True
                break
            e_prev = e_scf
            if it <= 2 and f_prev is not None:
                f_diis = 0.6 * f + 0.4 * f_prev
            else:
                f_diis = cdiis.update(self._ovlp, dm, f)
            f_prev = f
            lshift = self.level_shift if self.level_shift > 0.0 else (0.2 if it > 25 and gmax > 1e-3 else 0.0)
            if lshift > 0.0:
                p_virt = self._ovlp @ c[:, nocc:] @ c[:, nocc:].T @ self._ovlp
                f_diis = f_diis + lshift * p_virt
            eps, c = self._eigh(f_diis)

        return e_scf, e_xc, eps, c, converged, n_iter

    def _run_scf_uks(self):
        from pyscf import scf as pyscf_scf
        from pyscf.scf.diis import CDIIS

        na, nb = self.mol.nelec
        dm_a0, dm_b0 = pyscf_scf.uhf.init_guess_by_minao(self.mol)
        cdiis = CDIIS()
        e_prev = 0.0
        fa_prev = fb_prev = None
        converged = False
        e_xc = 0.0
        n_iter = 0

        j0 = self.fit_j.get_j(dm_a0 + dm_b0)
        ka0 = self.fit_j.get_k(dm_a0) if na > 0 else np.zeros_like(j0)
        kb0 = self.fit_j.get_k(dm_b0) if nb > 0 else np.zeros_like(j0)
        eps_a, ca = self._eigh(self._hcore + j0 - 0.5 * ka0)
        eps_b, cb = self._eigh(self._hcore + j0 - 0.5 * kb0)

        for it in range(1, self.max_cycle + 1):
            n_iter = it
            coa = ca[:, :na]
            cob = cb[:, :nb]
            dma = coa @ coa.T if na > 0 else np.zeros((self.mol.nao, self.mol.nao))
            dmb = cob @ cob.T if nb > 0 else np.zeros((self.mol.nao, self.mol.nao))
            dmt = dma + dmb

            j_mat = self.fit_j.get_j(dmt)
            ka_eff = (
                self.a_sr * self.fit_j.get_k_factors(coa) + (1.0 - self.a_sr) * self.fit_x.get_k_factors(coa)
                if na > 0
                else np.zeros_like(j_mat)
            )
            kb_eff = (
                self.a_sr * self.fit_j.get_k_factors(cob) + (1.0 - self.a_sr) * self.fit_x.get_k_factors(cob)
                if nb > 0
                else np.zeros_like(j_mat)
            )

            va_xc, vb_xc, e_xc, _ = _vxc_v7_uks(
                self.fit_j,
                coa,
                cob,
                x_scale=1.0 - self.a_sr,
                c_scale=1.0,
                omega_x=self.omega_x,
                omega_lo=self.omega_lo,
                omega_hi=self.omega_hi,
                c_mr_os=self.c_mr_os,
            )
            fa = self._hcore + j_mat - ka_eff + va_xc
            fb = self._hcore + j_mat - kb_eff + vb_xc
            e_scf = (
                self._enuc
                + float(np.sum(dmt * self._hcore))
                + 0.5 * float(np.sum(dmt * j_mat))
                - 0.5 * float(np.sum(dma * ka_eff))
                - 0.5 * float(np.sum(dmb * kb_eff))
                + e_xc
            )
            ga = fa @ dma @ self._ovlp - self._ovlp @ dma @ fa
            gb = fb @ dmb @ self._ovlp - self._ovlp @ dmb @ fb
            gmax = max(float(np.max(np.abs(ga))), float(np.max(np.abs(gb))))
            if it > 1 and abs(e_scf - e_prev) < self.conv_tol and gmax < max(1e-5, 100.0 * self.conv_tol):
                converged = True
                break
            e_prev = e_scf
            if it <= 2 and fa_prev is not None:
                fa_d = 0.6 * fa + 0.4 * fa_prev
                fb_d = 0.6 * fb + 0.4 * fb_prev
            else:
                f_pair = cdiis.update(self._ovlp, np.array([dma, dmb]), np.array([fa, fb]))
                fa_d, fb_d = f_pair[0], f_pair[1]
            fa_prev, fb_prev = fa, fb
            lshift = self.level_shift if self.level_shift > 0.0 else (0.2 if it > 25 and gmax > 1e-3 else 0.0)
            if lshift > 0.0:
                if na < self.mol.nao:
                    fa_d = fa_d + lshift * (self._ovlp @ ca[:, na:] @ ca[:, na:].T @ self._ovlp)
                if nb < self.mol.nao:
                    fb_d = fb_d + lshift * (self._ovlp @ cb[:, nb:] @ cb[:, nb:].T @ self._ovlp)
            eps_a, ca = self._eigh(fa_d)
            eps_b, cb = self._eigh(fb_d)

        return e_scf, e_xc, (eps_a, eps_b), (ca, cb), converged, n_iter

    def kernel(self) -> TenXCV7Result:
        if self.fit_j is None:
            self.build()
        t_scf0 = time.perf_counter()
        if not self.unrestricted:
            e_scf, e_xc, eps, c, conv, n_iter = self._run_scf_rks()
            t_scf = time.perf_counter() - t_scf0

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
                corr = _v7_corr_rks(
                    self.fit_j,
                    co_full,
                    ncore,
                    cv,
                    eo_act,
                    ev,
                    self._dyson_pts,
                    self.omega_lo,
                    self.omega_hi,
                    self.sigma2,
                    om,
                    wt,
                    ozaki_slices=self.ozaki_slices,
                )
            else:
                corr = dict(ec_drpa=0.0, ec_dyson=0.0, ec_mr_os=0.0, ec_os_hi=0.0, ec_os_lo=0.0, x_min=0.0,
                            t_grid=0.0, t_bia=0.0, t_dyson=0.0, t_mros=0.0)
            mo_e, mo_c = eps, c
        else:
            e_scf, e_xc, (eps_a, eps_b), (ca, cb), conv, n_iter = self._run_scf_uks()
            t_scf = time.perf_counter() - t_scf0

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
                    self.omega_hi,
                    self.sigma2,
                    om,
                    wt,
                    ozaki_slices=self.ozaki_slices,
                )
            else:
                corr = dict(ec_drpa=0.0, ec_dyson=0.0, ec_mr_os=0.0, ec_os_hi=0.0, ec_os_lo=0.0, x_min=0.0,
                            t_grid=0.0, t_bia=0.0, t_dyson=0.0, t_mros=0.0)
            mo_e, mo_c = (eps_a, eps_b), (ca, cb)

        e_tot = e_scf + corr["ec_dyson"] + self.c_mr_os * corr["ec_mr_os"]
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
