"""TenXC v3 physical GPU engine: range-separated hybrid SCF + GPU Sylvester RI-lr-dRPA + lr-rSE + lr-AC-SOSEX/AXK.

Implements the non-neural physical core of TenXC v3 (plans/tenxc-v3.md) natively on LoupDFT's GPU GTO engine:
- Tier 1 (TenXC-v3-SCF): short-range Chai-Head-Gordon PBE exchange + UEG-exact sr-dRPA-PBE (or sr-PBE) correlation
  on GPU grid, full-range Coulomb J via DensityFit(omega=0), and smooth long-range exact exchange K^lr(mu) via
  DensityFit(omega=mu) with optional neural_xc_hook(dm, grid) for the short-range neural residual.
- Tier 2 (TenXC-v3-5): post-SCF 100% long-range exact exchange, semi-canonical lr-rSE, and GPU Sylvester RI-lr-dRPA
  with optional GPU lr-AC-SOSEX (exact 1-electron self-correlation cancellation to all orders) or lr-AXK.

References:
- Gill & Adamson, Chem. Phys. Lett. 261, 105 (1996); Ahlrichs, PCCP 8, 3072 (2006) (range-separated Rys).
- Chai & Head-Gordon, J. Chem. Phys. 128, 084106 (2008); Iikura et al., J. Chem. Phys. 115, 3540 (2001) (SR PBE x).
- Goll, Werner & Stoll, PCCP 7, 3917 (2005); Zhu, Toulouse, Savin & Angyan, J. Chem. Phys. 132, 244108 (2010)
  (complementary sr-dRPA-PBE correlation).
- Eshuis, Yarkony & Furche, J. Chem. Phys. 132, 234114 (2010) (RI-dRPA Sylvester determinant).
- Ren, Tkatchenko, Rinke & Scheffler, PRL 106, 153003 (2011); Ren et al., PRB 88, 035120 (2013) (semi-canonical rSE).
- Jansen, Liu & Angyan, J. Chem. Phys. 133, 174106 (2010) (AC-SOSEX); Bates & Furche, J. Chem. Phys. 139, 171103 (2013) (AXK).
"""

from __future__ import annotations

import os
import time
import numpy as np


def imaginary_freq_quadrature(nomega: int = 24, delta_min: float = 0.1, delta_max: float = 20.0):
    """Modified Gauss-Legendre quadrature on [0, inf) for imaginary-frequency RPA integration
    (Eshuis, Yarkony & Furche, J. Chem. Phys. 132, 234114 (2010), Eq. 20):
        omega(x) = a * (1 + x) / (1 - x),   d omega / dx = 2 a / (1 - x)^2,
    with optimal scale a = sqrt(delta_min * delta_max). Achieves <1e-9 Eh accuracy at nomega = 24."""
    x, w = np.polynomial.legendre.leggauss(nomega)
    a = float(np.sqrt(max(delta_min, 1e-3) * max(delta_max, 0.5)))
    one_m_x = 1.0 - x
    omegas = a * (1.0 + x) / one_m_x
    weights = w * (2.0 * a) / (one_m_x * one_m_x)
    return omegas, weights


def compute_rse_closed_shell(f_target: np.ndarray, c: np.ndarray, nocc: int) -> tuple[float, float]:
    """Semi-canonical rSE (2nd-order Perturbative, Ren et al. PRL 106, 153003 (2011)) and resummed
    rSE(inf) (full eigenvalue difference of F_target, Ren et al. PRB 88, 035120 (2013), Eq. 26)
    for closed-shell orbitals c (nao x nao, S-orthonormal).

    Returns (e_rse_pt2, e_rse_resummed) in Hartree."""
    co = c[:, :nocc]
    cv = c[:, nocc:]
    f_oo = co.T @ f_target @ co
    f_vv = cv.T @ f_target @ cv
    f_ov = co.T @ f_target @ cv

    eo, uo = np.linalg.eigh(0.5 * (f_oo + f_oo.T))
    ev, uv = np.linalg.eigh(0.5 * (f_vv + f_vv.T))
    f_ov_sc = uo.T @ f_ov @ uv

    # 2nd-order semi-canonical rSE: 2 * sum_{ia} |f_{ia}|^2 / (eps_i - eps_a)
    denom = eo[:, None] - ev[None, :]
    e_rse_pt2 = float(2.0 * np.sum((f_ov_sc * f_ov_sc) / denom))

    # Full resummed rSE(inf): 2 * (sum_{i=1..nocc} eig(F_target)_i - sum_i eo_i)
    f_mo = c.T @ f_target @ c
    eig_full = np.linalg.eigvalsh(0.5 * (f_mo + f_mo.T))
    e_rse_resum = float(2.0 * (np.sum(eig_full[:nocc]) - np.sum(eo)))
    return e_rse_pt2, e_rse_resum


def compute_rse_spin(f_target: np.ndarray, c: np.ndarray, nocc: int) -> tuple[float, float]:
    """Same as compute_rse_closed_shell for a single spin channel (factor 1 instead of 2)."""
    if nocc <= 0 or nocc >= c.shape[1]:
        return 0.0, 0.0
    e2, einf = compute_rse_closed_shell(f_target, c, nocc)
    return 0.5 * e2, 0.5 * einf


class TenXC:
    """TenXC v3 native GPU physical baseline (RSH-SCF + GPU Sylvester RI-lr-dRPA + lr-rSE + optional lr-SOSEX/AXK).

    Parameters
    ----------
    mol : pyscf.gto.Mole
        Molecule and orbital basis.
    omega : float
        Range-separation parameter mu in bohr^-1 (default 0.42).
    a_lr_scf : float
        Fraction of long-range exact exchange included self-consistently in Tier-1 SCF (1.0 = full RSH-SCF,
        0.0 = semilocal SCF + post-SCF lr-HF/lr-rSE, 0.25 = hybrid Tier-1 SCF).
    sr_corr : str
        Short-range correlation model: "drpa" (UEG-exact sr-dRPA-PBE complement for lr-dRPA) or
        "sr_pbe" (pure Goll-Werner-Stoll sr-PBE for lr-dRPA + lr-AC-SOSEX/AXK).
    auxbasis : str or dict
        Auxiliary basis for full-Coulomb J (default "def2-universal-jkfit").
    auxbasis_lr : str or dict or None
        Auxiliary basis for long-range K^lr and RI-lr-dRPA (defaults to auxbasis).
    grid_level : int
        PySCF Becke grid level (default 3).
    coarse_grid_level : int or None
        Optional coarse grid for early SCF cycles (Lesson 1: level 0 to |[F,D]| < 1e-2).
    single_switch : float or None
        Optional FP32 early SCF threshold (Lesson 1: 1e-4, then FP64 ref + polar-aligned FP32 delta).
    nomega : int
        Number of imaginary-frequency Gauss-Legendre nodes (default 24).
    xring : str
        Exchange-ring correction: "none" (pure lr-dRPA), "sosex" (AC-SOSEX, all-order 1-el exact),
        or "axk" (Bates-Furche AXK).
    neural_xc_hook : callable or None
        Optional short-range neural residual callback fn(dm, grid) -> (e_nl, v_nl).
    """

    _XRING_MODES = {"none": 0, "sosex": 1, "axk": 2}

    def __init__(self, mol, omega: float = 0.42, a_lr_scf: float = 1.0, sr_corr: str = "drpa",
                 auxbasis="def2-universal-jkfit", auxbasis_lr=None, grid_level: int = 3,
                 conv_tol: float = 1e-9, conv_tol_grad: float | None = None, max_cycle: int = 80,
                 coarse_grid_level: int | None = None, coarse_switch: float = 1e-2,
                 single_switch: float | None = None, nomega: int = 24, xring: str = "none",
                 lindep_lr: float = 1e-9, neural_xc_hook=None, verbose: bool = False):
        if sr_corr not in ("drpa", "sr_pbe"):
            raise ValueError(f"sr_corr must be 'drpa' or 'sr_pbe', got {sr_corr}")
        if xring not in self._XRING_MODES:
            raise ValueError(f"xring must be one of {list(self._XRING_MODES)}, got {xring}")
        self.mol = mol
        self.omega = float(omega)
        self.a_lr_scf = float(a_lr_scf)
        self.sr_corr = sr_corr
        self.sr_kind = "sr_pbe_drpa" if sr_corr == "drpa" else "sr_pbe"
        self.auxbasis = auxbasis
        self.auxbasis_lr = auxbasis if auxbasis_lr is None else auxbasis_lr
        self.grid_level = grid_level
        self.conv_tol = conv_tol
        self.conv_tol_grad = conv_tol_grad if conv_tol_grad is not None else np.sqrt(conv_tol)
        self.max_cycle = max_cycle
        self.coarse_grid_level = coarse_grid_level
        self.coarse_switch = coarse_switch
        self.single_switch = single_switch
        self.nomega = int(nomega)
        self.xring = xring
        self.lindep_lr = lindep_lr
        self.neural_xc_hook = neural_xc_hook
        self.verbose = verbose

        self.timings: dict[str, float] = {}
        self.converged = False
        self.e_scf = 0.0
        self.e_tot = 0.0
        self.e_x_lr_hf = 0.0
        self.e_c_drpa = 0.0
        self.e_c_xring = 0.0
        self.e_c_rse = 0.0
        self.e_c_rse_resum = 0.0

    def _make_auxmol(self, aux):
        from pyscf import df
        if aux == "etb":
            aux = df.aug_etb(self.mol)
        return df.addons.make_auxmol(self.mol, aux)

    def build(self):
        from pyscf import dft
        from .gto import DensityFit

        t0 = time.perf_counter()
        self.s = self.mol.intor_symmetric("int1e_ovlp")
        self.h = self.mol.intor_symmetric("int1e_kin") + self.mol.intor_symmetric("int1e_nuc")
        if self.mol.has_ecp():
            self.h = self.h + self.mol.intor_symmetric("ECPscalar")

        # Auto-switch auxbasis to etb when overlap conditioning is poor (Lesson 4)
        s_eig_min = float(np.linalg.eigvalsh(self.s).min())
        aux_j = "etb" if (s_eig_min < 1e-7 and self.auxbasis != "etb") else self.auxbasis
        aux_lr = "etb" if (s_eig_min < 1e-7 and self.auxbasis_lr != "etb") else self.auxbasis_lr
        self.auxmol_j = self._make_auxmol(aux_j)
        self.auxmol_lr = self._make_auxmol(aux_lr)

        self.grids = dft.gen_grid.Grids(self.mol)
        self.grids.level = self.grid_level
        self.grids.build()
        self.coarse_grids = None
        if self.coarse_grid_level is not None and self.coarse_grid_level < self.grid_level:
            self.coarse_grids = dft.gen_grid.Grids(self.mol)
            self.coarse_grids.level = self.coarse_grid_level
            self.coarse_grids.build()
        t1 = time.perf_counter()

        # Build full-Coulomb J engine first, then range-separated LR engine (auto VRAM budgeting)
        self.fit_j = DensityFit(self.mol, self.auxmol_j, omega=0.0)
        t2 = time.perf_counter()
        self.fit_lr = DensityFit(self.mol, self.auxmol_lr, omega=self.omega, lindep=self.lindep_lr)
        t3 = time.perf_counter()

        self._on_grid = None
        if self.mol.spin == 0:
            self._use_grid(self.coarse_grids or self.grids)
        t4 = time.perf_counter()
        self.timings.update(
            grid_setup=t1 - t0,
            df_j_build=t2 - t1,
            df_lr_build=t3 - t2,
            grid_upload=t4 - t3,
        )
        return self

    def _use_grid(self, g):
        if self._on_grid is not g:
            self.fit_j.set_grid(g.coords, g.weights)
            self._on_grid = g

    def _diag(self, f):
        if self.mol.nao >= 200 and os.environ.get("LOUPDFT_GTO_GPU_EIGH", "1") != "0":
            return self.fit_j.eigh(0.5 * (f + f.T), self.s)
        from scipy.linalg import eigh
        return eigh(0.5 * (f + f.T), self.s)

    def _veff_closed(self, co, return_parts: bool = False):
        """Effective potential and 2e+XC energy for closed-shell D = co co^T (where co = sqrt(2) C_occ)."""
        dm = co @ co.T
        j = self.fit_j.get_j(dm)
        e_j = 0.5 * float(np.einsum("ij,ji->", dm, j))
        veff = j.copy()

        # Short-range exchange + sr correlation on GPU grid
        e_sr, nel, v_sr = self.fit_j.vxc(None, self.sr_kind, 1.0, 1.0, factors=co, omega=self.omega)
        veff += v_sr
        e_xc = e_sr

        # If a_lr_scf < 1.0, add (1 - a_lr_scf) * E_{x,lr}^{PBE} = (1 - a_lr_scf) * (E_x^{PBE} - E_{x,sr}^{PBE})
        if self.a_lr_scf < 1.0:
            w_sl = 1.0 - self.a_lr_scf
            e_pbe_x, _, v_pbe_x = self.fit_j.vxc(None, "pbe", 1.0, 0.0, factors=co)
            e_sr_x, _, v_sr_x = self.fit_j.vxc(None, self.sr_kind, 1.0, 0.0, factors=co, omega=self.omega)
            veff += w_sl * (v_pbe_x - v_sr_x)
            e_xc += w_sl * (e_pbe_x - e_sr_x)

        k_lr = None
        e_k_lr = 0.0
        if self.a_lr_scf != 0.0 or return_parts:
            k_lr = self._k_lr_of(co)
            e_k_lr = -0.25 * float(np.einsum("ij,ji->", dm, k_lr))
            if self.a_lr_scf != 0.0:
                veff -= 0.5 * self.a_lr_scf * k_lr

        if self.neural_xc_hook is not None:
            e_nl, v_nl = self.neural_xc_hook(dm, self._on_grid)
            veff += v_nl
            e_xc += e_nl

        e_tot_2e = e_j + self.a_lr_scf * e_k_lr + e_xc
        self.nelec_grid = nel
        if return_parts:
            return veff, e_tot_2e, {"j": j, "k_lr": k_lr, "v_sr": v_sr, "e_j": e_j, "e_k_lr": e_k_lr, "e_sr": e_sr}
        return veff, e_tot_2e

    def _k_lr_of(self, co):
        """Long-range exact exchange K^lr(D = co co^T) with optional polar-aligned incremental FP32 updates."""
        if self._kref_pending and co.shape[1] == self.mol.nelectron // 2:
            self._kref_pending = False
            self.fit_lr.set_k_single(False)
            self.fit_lr.set_k_right(co)
            k = self.fit_lr.get_k_right([co])[0]
            self._kref = (co.copy(), k)
            return k
        if self._kref is None or co.shape != self._kref[0].shape:
            return self.fit_lr.get_k_factors(co)
        cr, kref = self._kref
        w, _, vt = np.linalg.svd(co.T @ self.s @ cr)
        d = co @ (w @ vt) - cr
        self.fit_lr.set_k_single(True)
        try:
            m = self.fit_lr.get_k_right([d])[0]
            k = kref + m + m.T + self.fit_lr.get_k_factors(d)
        finally:
            self.fit_lr.set_k_single(False)
        return k

    def _run_scf_closed(self, dm0=None):
        from pyscf import scf

        t0 = time.perf_counter()
        nocc = self.mol.nelectron // 2
        occ = np.zeros(self.mol.nao)
        occ[:nocc] = 2.0
        if dm0 is None:
            dm0 = scf.hf.init_guess_by_minao(self.mol)

        w0, u0 = np.linalg.eigh(dm0)
        keep = w0 > 1e-12 * max(w0.max(), 1e-300)
        self._kref, self._kref_pending = None, False
        single = self.single_switch is not None
        self.fit_lr.set_k_single(single)
        self.fit_j.set_k_single(single)

        veff0, _ = self._veff_closed(u0[:, keep] * np.sqrt(w0[keep]))
        e, c = self._diag(self.h + veff0)
        enuc = self.mol.energy_nuc()
        diis_f, diis_e = [], []
        e_old = None
        self.converged = False
        for it in range(1, self.max_cycle + 1):
            co = c[:, :nocc] * np.sqrt(2.0)
            dm = co @ co.T
            veff, e2 = self._veff_closed(co)
            f = self.h + veff
            e_tot = float(np.einsum("ij,ji->", dm, self.h)) + e2 + enuc
            err = f @ dm @ self.s - self.s @ dm @ f
            errn = float(np.abs(err).max())
            if self.verbose:
                print(f"TenXC-SCF {it:3d} E={e_tot:.10f} |[F,D]|={errn:.2e}", flush=True)

            to_grid = (self._on_grid is not self.grids) and (errn < self.coarse_switch)
            to_double = single and (errn < self.single_switch) and (self._on_grid is self.grids)
            if to_grid or to_double:
                if to_grid:
                    self._use_grid(self.grids)
                if to_double or (single and errn < self.single_switch and self._on_grid is self.grids):
                    single = False
                    self.fit_lr.set_k_single(False)
                    self.fit_j.set_k_single(False)
                    self._kref_pending = (self.a_lr_scf != 0.0)
                diis_f, diis_e = [], []
                veff, e2 = self._veff_closed(co)
                f = self.h + veff
                e_tot = float(np.einsum("ij,ji->", dm, self.h)) + e2 + enuc
                err = f @ dm @ self.s - self.s @ dm @ f
                errn = float(np.abs(err).max())
                e_old = None
            elif e_old is not None and abs(e_tot - e_old) < self.conv_tol and errn < self.conv_tol_grad:
                self.converged = True
                break

            e_old = e_tot
            diis_f.append(f)
            diis_e.append(err)
            if len(diis_f) > 8:
                diis_f.pop(0)
                diis_e.pop(0)
            nd = len(diis_f)
            b = -np.ones((nd + 1, nd + 1))
            b[nd, nd] = 0.0
            for i in range(nd):
                for j in range(nd):
                    b[i, j] = float(np.einsum("ij,ij->", diis_e[i], diis_e[j]))
            rhs = np.zeros(nd + 1)
            rhs[nd] = -1.0
            try:
                x = np.linalg.solve(b, rhs)[:nd]
                f = sum(xi * fi for xi, fi in zip(x, diis_f))
            except np.linalg.LinAlgError:
                pass
            e, c = self._diag(f)

        self.fit_lr.set_k_single(False)
        self.fit_j.set_k_single(False)
        self._kref, self._kref_pending = None, False
        self._use_grid(self.grids)
        co_prev = c[:, :nocc] * np.sqrt(2.0)
        veff, _ = self._veff_closed(co_prev)
        e, c = self._diag(self.h + veff)
        co_final = c[:, :nocc] * np.sqrt(2.0)
        veff, e2, self._final_parts = self._veff_closed(co_final, return_parts=True)
        self.e_scf = float(np.einsum("ij,ji->", co_final @ co_final.T, self.h)) + e2 + enuc
        self.mo_energy, self.mo_coeff, self.mo_occ = e, c, occ
        self.cycles = it
        self.timings["scf"] = time.perf_counter() - t0
        return self.e_scf

    def _run_scf_one_electron(self):
        """Exact 1-electron (N_alpha = 1, N_beta = 0, e.g. H atom / stretched H2+) RSH-SCF.
        For 1 electron, exact correlation is 0 and J[D] - K_full[D] = 0; with range separation,
        E_x_sr(rho_a) + E_x_lr^HF(D) + E_J(D) is evaluated with spin-polarized ITYH-PBE short-range exchange."""
        t0 = time.perf_counter()
        enuc = self.mol.energy_nuc()

        # Exact 1-electron core guess
        e, c = self._diag(self.h)
        e_old = None
        self.converged = False
        for it in range(1, self.max_cycle + 1):
            ca = c[:, :1]
            da = ca @ ca.T
            j = self.fit_j.get_j(da)
            k_lr = self.fit_lr.get_k_factors(ca)
            # Spin-polarized ITYH-PBE short-range exchange via exact spin scaling:
            # E_x[rho_a, 0] = 0.5 * E_x[2 rho_a] (exact! V_x[rho_a, 0] = V_x[2 rho_a])
            # Evaluate on GPU using factors = sqrt(2) * ca (density 2 * da)!
            self._use_grid(self.grids)
            e_sr_2, _, v_sr_2 = self.fit_j.vxc(None, self.sr_kind, 1.0, 0.0, factors=ca * np.sqrt(2.0), omega=self.omega)
            e_sr_x = 0.5 * e_sr_2
            v_sr_x = v_sr_2

            # Note: for 1-electron spin-polarized system, correlation is identically 0 for self-interaction-free
            # functionals; we also record sr-correlation if desired, or strictly 0 for 1-el spin-polarized PBE.
            f = self.h + j + v_sr_x - self.a_lr_scf * k_lr
            if self.a_lr_scf < 1.0:
                e_pbe_2, _, v_pbe_2 = self.fit_j.vxc(None, "pbe", 1.0, 0.0, factors=ca * np.sqrt(2.0))
                f += (1.0 - self.a_lr_scf) * (v_pbe_2 - v_sr_x)
                e_sr_x += (1.0 - self.a_lr_scf) * (0.5 * e_pbe_2 - e_sr_x)

            e_j = 0.5 * float(np.einsum("ij,ji->", da, j))
            e_k_lr = -0.5 * float(np.einsum("ij,ji->", da, k_lr))
            e_tot = float(np.einsum("ij,ji->", da, self.h)) + e_j + self.a_lr_scf * e_k_lr + e_sr_x + enuc
            err = f @ da @ self.s - self.s @ da @ f
            errn = float(np.abs(err).max())
            if e_old is not None and abs(e_tot - e_old) < self.conv_tol and errn < self.conv_tol_grad:
                self.converged = True
                break
            e_old = e_tot
            e, c = self._diag(f)

        self.e_scf = e_tot
        self.mo_energy = e
        self.mo_coeff = c
        self.mo_occ = np.zeros(self.mol.nao)
        self.mo_occ[0] = 1.0
        self._final_parts = {"j": j, "k_lr": k_lr, "v_sr": v_sr_x, "e_j": e_j, "e_k_lr": e_k_lr, "e_sr": e_sr_x}
        self.cycles = it
        self.timings["scf"] = time.perf_counter() - t0
        return self.e_scf

    def kernel(self, dm0=None) -> float:
        """Run full TenXC v3 calculation (Tier-1 SCF + Tier-2 post-SCF lr-HF, lr-rSE, lr-dRPA [+ lr-SOSEX/AXK])."""
        t_all = time.perf_counter()
        if not hasattr(self, "fit_j"):
            self.build()

        if self.mol.nelectron == 1:
            self._run_scf_one_electron()
            nocc = 1
            co = self.mo_coeff[:, :1]
            cv = self.mo_coeff[:, 1:]
            eo = self.mo_energy[:1]
            ev = self.mo_energy[1:]
            spin_factor = 1.0
            # Post-SCF exact 100% lr-HF exchange
            da = co @ co.T
            e_sr_2, _, v_sr_x = self.fit_j.vxc(None, self.sr_kind, 1.0, 0.0, factors=co * np.sqrt(2.0), omega=self.omega)
            e_sr = 0.5 * e_sr_2
            k_lr = self.fit_lr.get_k_factors(co)
            self.e_x_lr_hf = -0.5 * float(np.einsum("ij,ji->", da, k_lr))
            e_base = float(np.einsum("ij,ji->", da, self.h)) + 0.5 * float(np.einsum("ij,ji->", da, self._final_parts["j"])) + e_sr + self.e_x_lr_hf + self.mol.energy_nuc()
            f_rsh = self.h + self._final_parts["j"] + v_sr_x - k_lr
            t_rse0 = time.perf_counter()
            self.e_c_rse, self.e_c_rse_resum = compute_rse_spin(f_rsh, self.mo_coeff, 1)
            self.timings["rse"] = time.perf_counter() - t_rse0
        else:
            if self.mol.spin != 0:
                raise NotImplementedError("TenXC GPU engine currently supports closed-shell and 1-electron open-shell systems")
            self._run_scf_closed(dm0=dm0)
            nocc = self.mol.nelectron // 2
            co = self.mo_coeff[:, :nocc]
            cv = self.mo_coeff[:, nocc:]
            eo = self.mo_energy[:nocc]
            ev = self.mo_energy[nocc:]
            spin_factor = 2.0

            # Post-SCF 100% long-range exact exchange + short-range energy on converged orbitals
            co_s2 = co * np.sqrt(2.0)
            dm = co_s2 @ co_s2.T
            parts = self._final_parts
            self.e_x_lr_hf = parts["e_k_lr"]
            e_base = float(np.einsum("ij,ji->", dm, self.h)) + parts["e_j"] + parts["e_sr"] + self.e_x_lr_hf + self.mol.energy_nuc()
            if self.neural_xc_hook is not None:
                e_nl, _ = self.neural_xc_hook(dm, self.grids)
                e_base += e_nl

            # Semi-canonical lr-rSE against full RSH Fock operator (a_lr = 1.0)
            t_rse0 = time.perf_counter()
            f_rsh = self.h + parts["j"] + parts["v_sr"] - 0.5 * parts["k_lr"]
            self.e_c_rse, self.e_c_rse_resum = compute_rse_closed_shell(f_rsh, self.mo_coeff, nocc)
            self.timings["rse"] = time.perf_counter() - t_rse0

        # GPU Sylvester RI-lr-dRPA (+ optional AC-SOSEX / AXK)
        dmin = float(ev[0] - eo[-1])
        dmax = float(ev[-1] - eo[0])
        omegas, weights = imaginary_freq_quadrature(self.nomega, delta_min=max(dmin, 0.05), delta_max=max(dmax, 1.0))
        xmode = self._XRING_MODES[self.xring]
        t_rpa0 = time.perf_counter()
        self.e_c_drpa, self.e_c_xring, rpa_t = self.fit_lr.ri_drpa(
            co, cv, eo, ev, omegas, weights, spin_factor=spin_factor, xring_mode=xmode
        )
        self.timings["rpa_total"] = time.perf_counter() - t_rpa0
        for k, v in rpa_t.items():
            self.timings[f"rpa_{k}"] = v

        self.e_base = e_base
        self.e_tot = e_base + self.e_c_rse + self.e_c_drpa + self.e_c_xring
        self.timings["total"] = time.perf_counter() - t_all
        return self.e_tot
