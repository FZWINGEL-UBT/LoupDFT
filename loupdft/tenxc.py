"""TenXC v3 physical GPU engine: range-separated hybrid SCF + GPU Sylvester RI-lr-dRPA + lr-rSE + lr-AC-SOSEX/AXK.

Implements the non-neural physical core of TenXC v3 (plans/tenxc-v3.md) natively on LoupDFT's GPU GTO engine:
- Tier 1 (TenXC-v3-SCF): short-range PBE or r2SCAN model exchange and fitted complementary correlation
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


def _gap_ratio(n, lo, hi):
    if not isinstance(n, (int, np.integer)) or n < 1 or not 0 < lo <= hi < np.inf:
        raise ValueError("quadrature requires a positive integer point count and finite 0 < delta_min <= delta_max")
    return float(hi) / float(lo)


def _elliptic_grid(n, ratio, *, midpoint):
    """Jacobi grid with k'=1/ratio.
    K=K(1−k'²) in parameter notation, asymptotically log(4/k'); see DLMF §19.12.
    Reflect about K/2 via DLMF §22.4 to avoid loss of precision close to K.
    """
    from scipy.special import ellipj, ellipkm1

    m1 = (1. / ratio) ** 2
    m = 1. - m1
    if m == 1.:
        raise ValueError("excitation gap ratio too wide for the elliptic grid: parameter rounds to 1")
    length = ellipkm1(m1)
    p = (np.arange(n) + 0.5) / n if midpoint else np.linspace(0., 1., n)
    sn, cn, dn, _ = ellipj(length * np.minimum(p, 1. - p), m)
    return length, p <= .5, sn, cn, dn


def imaginary_freq_quadrature(nomega: int = 24, delta_min: float = 0.1, delta_max: float = 20.0):
    """Positive midpoint rule on [0, K] with omega = lo sn(u)/cn(u), omega' = lo dn(u)/cn²(u).
    Maps the low and high poles of the imaginary-frequency response to comparable scales.
    Allow a factor two above the largest bare gap for collective modes (not a spectral bound).
    See DLMF §§22.4, 22.13 and Eshuis et al., JCP 132, 234114 (2010) for the RPA integral.
    """
    ratio = _gap_ratio(nomega, delta_min, delta_max)
    if nomega == 1:
        # One pole: equalize endpoint values of g(x)=x³/(x²+s)², x=d/dmin.
        # Its maximum is at sqrt(3s); balance the two relative errors for OS.
        s = ratio**1.5 / (ratio + np.sqrt(ratio) + 1.)
        w = (np.pi / 2) / ((1. + s)**-2 + 9. / (16. * np.sqrt(3. * s)))
        return np.array([delta_min * np.sqrt(s)]), np.array([delta_min * w])
    length, lower, sn, cn, dn = _elliptic_grid(nomega, 2. * ratio, midpoint=True)
    lo, hi = delta_min, 2. * delta_max
    omegas = np.where(lower, lo * sn / cn, hi * cn / sn)
    weights = (length / nomega) * dn * np.where(lower, lo / cn**2, hi / sn**2)
    return omegas, weights


def compute_rse_closed_shell(f_target: np.ndarray, c: np.ndarray, nocc: int,
                             return_orbitals: bool = False, rse_mode: str = "pt2"):
    """Semi-canonical rSE (2nd-order Perturbative, Ren et al. PRL 106, 153003 (2011)) and resummed
    rSE(inf) (full eigenvalue difference of F_target, Ren et al. PRB 88, 035120 (2013), Eq. 26)
    for closed-shell orbitals c (nao x nao, S-orthonormal).

    Returns (e_rse_pt2, e_rse_resummed) in Hartree, or
    (e_rse_pt2, e_rse_resummed, co_sc, cv_sc, eo_sc, ev_sc) when return_orbitals=True."""
    if nocc <= 0 or nocc >= c.shape[1]:
        if return_orbitals:
            return 0.0, 0.0, c[:, :nocc], c[:, nocc:], np.zeros(nocc), np.zeros(c.shape[1] - nocc)
        return 0.0, 0.0
    f_mo = c.T @ f_target @ c
    f_oo = f_mo[:nocc, :nocc]
    f_vv = f_mo[nocc:, nocc:]
    f_ov = f_mo[:nocc, nocc:]

    eo, uo = np.linalg.eigh(0.5 * (f_oo + f_oo.T))
    ev, uv = np.linalg.eigh(0.5 * (f_vv + f_vv.T))
    # Full resummed rSE(inf): 2 * (sum_{i=1..nocc} eig(F_target)_i - sum_i eo_i) — finite even at gap inversion
    eig_full = np.linalg.eigvalsh(0.5 * (f_mo + f_mo.T))
    e_rse_resum = float(2.0 * (np.sum(eig_full[:nocc]) - np.sum(eo)))
    if ev[0] - eo[-1] <= 1e-14:
        if rse_mode != "resum":
            raise ValueError("rSE requires a positive semicanonical target gap")
        e_rse_pt2 = float("nan")
    else:
        f_ov_sc = uo.T @ f_ov @ uv
        # 2nd-order semi-canonical rSE: 2 * sum_{ia} |f_{ia}|^2 / (eps_i - eps_a)
        denom = eo[:, None] - ev[None, :]
        e_rse_pt2 = float(2.0 * np.sum((f_ov_sc * f_ov_sc) / denom))
    if return_orbitals:
        return e_rse_pt2, e_rse_resum, c[:, :nocc] @ uo, c[:, nocc:] @ uv, eo, ev
    return e_rse_pt2, e_rse_resum


def compute_rse_spin(f_target: np.ndarray, c: np.ndarray, nocc: int,
                     return_orbitals: bool = False, rse_mode: str = "pt2"):
    """Same as compute_rse_closed_shell for a single spin channel (factor 1 instead of 2)."""
    if nocc <= 0 or nocc >= c.shape[1]:
        if return_orbitals:
            return 0.0, 0.0, c[:, :nocc], c[:, nocc:], np.zeros(nocc), np.zeros(c.shape[1] - nocc)
        return 0.0, 0.0
    res = compute_rse_closed_shell(f_target, c, nocc, return_orbitals=return_orbitals, rse_mode=rse_mode)
    if return_orbitals:
        return 0.5 * res[0], 0.5 * res[1], res[2], res[3], res[4], res[5]
    return 0.5 * res[0], 0.5 * res[1]

def laplace_quadrature(npoints: int = 10, delta_min: float = 0.2, delta_max: float | None = None):
    """Positive exponential sum for 1/D on [2 delta_min, 2 delta_max], D = d_ia + d_jb.
    Without an upper gap estimate assume at least 20 Ha. The kernel supplies both active bounds.

    Project multiplication by time onto orthonormal decaying exponentials, the spectral
    quadrature idea of Golub & Welsch (Math. Comp. 23, 221, 1969) in a non-polynomial basis.
    The inverse-dn rates span both active bounds on the Jacobi grid (DLMF §§22.4, 22.5).
    This is an approximation, not a minimax fit. Equal rates give Gauss-Laguerre.
    """
    from scipy.linalg import solve_continuous_lyapunov

    if delta_max is None:
        delta_max = max(20., delta_min)
    ratio = _gap_ratio(npoints, delta_min, delta_max)
    if npoints == 1:
        # For x=D/(2 dmin), equalize x exp(-t x) at 1 and ratio, then balance
        # the endpoint and peak (x=1/t) errors. One node cannot resolve a broad range.
        t = np.log(ratio) / (ratio - 1.) if ratio > 1. else 1.
        w = 2. / (np.exp(-t) + 1. / (np.e * t))
        return np.array([t / (2. * delta_min)]), np.array([w / (2. * delta_min)])
    _, lower, _, _, dn = _elliptic_grid(npoints, ratio, midpoint=False)
    rates = np.where(lower, 1. / dn, dn * ratio)
    # Anchor at the smallest gap. At high order the longest time grows on the
    # Laguerre scale (~4n at equal rates); keep rates[0]*t near or below 64
    # to avoid magnifying roundoff in squared eigenvector components by >exp(64).
    rates[0] = min(1., 16. / np.sum(1. / rates))
    b = np.sqrt(rates)
    a = np.tril(np.outer(b, b), -1) + np.diag(.5 * rates)
    # f(t) = exp(-A t)b, A+Aᵀ=bbᵀ ⇒ ∫ffᵀ dt=I. Integration by parts gives
    # AM+MAᵀ=I for M=∫t ffᵀ dt, without forming an ill-conditioned Cauchy Gramian.
    moment = solve_continuous_lyapunov(a, np.eye(npoints))
    t, v = np.linalg.eigh(moment)
    # f₀² = rates[0] exp(-rates[0] t); rescale t = 2 delta_min u.
    w = v[0]**2 * np.exp(rates[0] * t) / rates[0]
    return t / (2. * delta_min), w / (2. * delta_min)


def kappa_laplace_quadrature(n_half: int = 6, kappa: float = 1.45):
    """Finite-interval Laplace quadrature for Lee-Head-Gordon kappa-regularized OS-MP2:
      (1 - exp(-kappa * D))^2 / D = int_0^kappa exp(-u D) du - int_kappa^(2 kappa) exp(-u D) du.
    Uses exponential clustering u = kappa * (exp(c*s) - 1)/(exp(c) - 1) on [0, kappa] and linear GL on
    [kappa, 2 kappa]. Only the integral identity, not the finite quadrature, is exact.
    Ref: J. Lee & M. Head-Gordon, J. Chem. Theory Comput. 14, 5203 (2018).
    """
    n1 = max(14, int(n_half) + 8)
    n2 = max(6, int(n_half))
    c = 6.0
    ec = np.expm1(c)
    t1, wt1 = np.polynomial.legendre.leggauss(n1)
    s1 = 0.5 * (t1 + 1.0)
    u1 = kappa * np.expm1(c * s1) / ec
    w1 = 0.5 * wt1 * (kappa * c * np.exp(c * s1) / ec)
    t2, wt2 = np.polynomial.legendre.leggauss(n2)
    s2 = 0.5 * (t2 + 1.0)
    u2 = kappa + kappa * s2
    w2 = -0.5 * wt2 * kappa
    return np.ascontiguousarray(np.concatenate([u1, u2]), float), np.ascontiguousarray(np.concatenate([w1, w2]), float)

def num_core_orbitals(mol, freeze_3d_semicore: bool = False) -> int:
    """Chemical frozen-core doubly-occupied orbital count (ORCA/GMTKN55 semicore convention).
    Keeps 1s active on Li/Be (c=0), 2s2p active on Na/Mg (He core, c=1), and 3s3p semicore
    active on K-Zn (Ne core, c=5) by default to avoid 3-10 kcal/mol alkali/alkaline-earth
    and 3d transition-metal errors (Pierloot et al., JCTC 13, 537 (2017)); pass
    freeze_3d_semicore=True to freeze the Ar core (c=9) on K-Zn."""
    ncore = 0
    for ia in range(mol.natm):
        z = int(mol.atom_charge(ia))
        if mol.has_ecp():
            z += int(mol.atom_nelec_core(ia))
        if z <= 4:
            c = 0
        elif z <= 12:
            c = 1
        elif z <= 18:
            c = 5
        elif z <= 30:
            c = 9 if freeze_3d_semicore else 5
        elif z <= 36:
            c = 9
        elif z <= 54:
            c = 18
        else:
            c = 27
        if mol.has_ecp():
            c = max(0, c - int(mol.atom_nelec_core(ia)) // 2)
        ncore += c
    return ncore


def _has_d_or_f_metal(mol) -> bool:
    """Return True if molecule contains any d- or f-block transition/lanthanide/actinide metal."""
    from pyscf import gto
    for ia in range(mol.natm):
        z = int(gto.charge(mol.atom_pure_symbol(ia)))
        if (21 <= z <= 30) or (39 <= z <= 48) or (57 <= z <= 80) or (89 <= z <= 112):
            return True
    return False


def _fermi_occ(eps: np.ndarray, nelec: int, sigma: float, max_occ: float = 1.0) -> np.ndarray:
    """Fermi-Dirac fractional occupations summing to nelec with smearing width sigma (Eh)."""
    n = len(eps)
    if nelec <= 0:
        return np.zeros(n)
    if nelec >= n * max_occ:
        return np.full(n, max_occ)
    if sigma <= 1e-12:
        occ = np.zeros(n)
        nfull = int(nelec // max_occ)
        occ[:nfull] = max_occ
        rem = nelec - nfull * max_occ
        if rem > 0 and nfull < n:
            occ[nfull] = rem
        return occ
    lo = float(eps.min()) - 20.0 * sigma
    hi = float(eps.max()) + 20.0 * sigma
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        x = np.clip((eps - mid) / sigma, -60.0, 60.0)
        f = max_occ / (1.0 + np.exp(x))
        if float(f.sum()) < nelec:
            lo = mid
        else:
            hi = mid
    x = np.clip((eps - 0.5 * (lo + hi)) / sigma, -60.0, 60.0)
    return max_occ / (1.0 + np.exp(x))


def prune_auxmol_lr(auxmol, omega: float, thr: float = 1e-6, *, return_metric: bool = False):
    """Pivoted-Cholesky shell pruning of auxiliary basis for smooth erf(omega r)/r kernel.
    Stops when max diagonal residual of M^{lr}_{PQ} drops below `thr`, keeping only active shells.
    This is an energy approximation, not an error bound. Pivot changes can be discontinuous in geometry.
    When `return_metric=True`, returns `(pruned_auxmol, m_sub)` reusing the computed `int2c2e` matrix.
    """
    if thr <= 0.0 or omega <= 0.0:
        return (auxmol, None) if return_metric else auxmol
    with auxmol.with_range_coulomb(omega):
        m = auxmol.intor("int2c2e")
    n = m.shape[0]
    piv_arr = None
    try:
        from scipy.linalg import lapack

        _, piv_1, rank, info = lapack.dpstrf(m, lower=1, tol=float(thr))
        if info >= 0 and rank > 0:
            piv_arr = np.asarray(piv_1[: int(rank)], dtype=np.intp) - 1
        elif info >= 0 and rank == 0:
            piv_arr = np.empty(0, dtype=np.intp)
    except Exception:
        piv_arr = None

    if piv_arr is None:
        diag = np.diag(m).copy()
        L = np.zeros((n, n))
        piv = []
        for k in range(n):
            i = int(np.argmax(diag))
            if diag[i] < thr:
                break
            piv.append(i)
            r = np.sqrt(diag[i])
            v = m[:, i] - L[:, :k] @ L[i, :k]
            L[:, k] = v / r
            diag -= L[:, k] ** 2
            diag[i] = 0.0
        piv_arr = np.asarray(piv, dtype=np.intp)

    if piv_arr.size == 0:
        return (auxmol, np.ascontiguousarray(m)) if return_metric else auxmol
    ao_loc = auxmol.ao_loc_nr()
    keep_shells = [s for s in range(auxmol.nbas) if np.any((piv_arr >= ao_loc[s]) & (piv_arr < ao_loc[s + 1]))]
    if len(keep_shells) >= auxmol.nbas:
        return (auxmol, np.ascontiguousarray(m)) if return_metric else auxmol
    sub = auxmol.copy()
    sub._bas = np.ascontiguousarray(auxmol._bas[keep_shells])
    if return_metric:
        keep_ao = np.concatenate([np.arange(ao_loc[s], ao_loc[s + 1]) for s in keep_shells])
        return sub, np.ascontiguousarray(m[np.ix_(keep_ao, keep_ao)])
    return sub


class TenXC:
    """TenXC v3 native GPU physical engine (RSH-SCF + GPU Sylvester RI-lr-dRPA + lr-rSE + sr+cross OS-MP2).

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
        "drpa" adds the fitted beyond-dRPA term; "sr_pbe" omits it. With sr_x="r2scan" both
        use scaled r2SCAN correlation, not PBE.
    sr_x : str
        "chg" (default), "hjs" or "r2scan" (HJS hole ratio times full r2SCAN exchange).
    lr_prune : float
        Optional pivoted-Cholesky threshold for long-range fitting only. Not for gradients.
    rpa_f32 : bool
        Request single-precision B_ov and response products for dRPA and OS-MP2; exchange
        rings use the double path. The Cholesky/logdet and scalar reductions are double.
    response_gpus : count, ordinal string or sequence, optional
        Explicitly split correlation nodes. SCF and all dense fits stay on the first ordinal.
        Requires an in-core transition tensor on each card; exchange rings are unsupported.
        ``response_layout`` reports native node ownership and wall time per leg. With None
        the original single-device and automatic streaming paths remain in effect.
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
        Number of imaginary-frequency nodes (default 24).
    n_laplace : int
        Number of unregularized OS exponential nodes (default 10); zero uses frequency nodes.
        With kappa > 0 the separate finite-interval rule uses two panels.
    xring : str
        Exchange-ring correction: "none" (pure lr-dRPA), "sosex" (AC-SOSEX, all-order 1-el exact),
        or "axk" (Bates-Furche AXK).
    neural_xc_hook : callable or None
        Optional short-range neural residual callback fn(dm, grid) -> (e_nl, v_nl).
    """

    _XRING_MODES = {"none": 0, "sosex": 1, "axk": 2}
    _SCREENED = dict(omega=.42, a_lr_scf=1., a_sr_scf=0., a_sr=.5, sr_x="r2scan", sr_corr="drpa",
                     c_sr_scale=.5, c_sr_os=.5, sr_mp2_mode="sr_cross", kappa=0., frozen_core=True,
                     lr_prune=1.e-6, lr_compress=0., lindep_lr=1.e-9, rpa_ozaki_slices=0,
                     auxbasis="def2-universal-jkfit", auxbasis_lr="def2-universal-jkfit",
                     grid_level=3, nomega=20, n_laplace=10, xring="none", neural_xc_hook=None)

    _V4_DEFAULTS = dict(
        omega=0.42, a_lr_scf=1.0, a_sr_scf=0.5, a_sr=0.5, sr_x="r2scan_ityh", sr_corr="drpa",
        c_sr_scale=0.5, c_sr_os=0.50, c_sr_ss=0.25, sr_mp2_mode="sr_cross", mp2_exact=True,
        corr_orbitals="scf", rse_mode="pt2", frozen_core=True,
        lr_compress=1.0e-6, lr_prune=0.0, lindep_lr=1.0e-9,
        auxbasis="def2-universal-jkfit", grid_level=3, nomega=20, xring="none",
        vv10_scale=0.0, vv10_b=15.0, vv10_c=0.0093, vv10_grid_level=1,
    )
    # Weigend et al., CPL 294, 143 (1998); Hellweg et al., TCA 117, 587 (2007);
    # Rappoport & Furche, JCP 133, 134105 (2010) (diffuse def2-*d correlation RI fits;
    # PySCF ships def2-qzvppd-rifit for both def2-qzvpd and def2-qzvppd).
    _RIFIT_MAP = {
        "def2-svp": "def2-svp-rifit",
        "def2-svpd": "def2-svpd-rifit",
        "def2-tzvp": "def2-tzvp-rifit",
        "def2-tzvpd": "def2-tzvpd-rifit",
        "def2-tzvpp": "def2-tzvpp-rifit",
        "def2-tzvppd": "def2-tzvppd-rifit",
        "def2-qzvp": "def2-qzvp-rifit",
        "def2-qzvpd": "def2-qzvppd-rifit",
        "def2-qzvpp": "def2-qzvpp-rifit",
        "def2-qzvppd": "def2-qzvppd-rifit",
    }
    _RIFIT_BASES = frozenset(_RIFIT_MAP)

    @classmethod
    def v4(cls, mol, *, kappa: float = 0.0, sigma2: float = 0.0, reg_mode: str = "auto",
           c_sr_ss: float | None = None,
           vv10_scale: float | None = None, auxbasis_corr="auto",
           xring: str | None = None, sr_corr: str | None = None,
           lr_compress: float | None = None, nomega: int | None = None,
           rpa_f32: bool = True, coarse_grid_level: int | None = 0,
           single_switch: float | None = 3.0e-6, conv_tol: float = 1.0e-9,
           conv_tol_grad: float | None = None, max_cycle: int = 80,
           unrestricted: bool | None = None, restricted_open: bool = False,
           scf_solver: str = "auto", warm_start: str = "auto",
           stability_check: str | bool = "auto", solvent=None, embedding=None,
           auxbasis=None, grid_level: int | None = None,
           verbose: bool = False, gpus=None, response_gpus=None):
        """Validated TenXC v4 molecular preset (closed-shell, open-shell UKS/ROKS, and 3d-TM).

        Uses exact-constraint ITYH short-range r²SCAN exchange (sr_x="r2scan_ityh", omega=0.42),
        50% SR exact exchange in SCF and target, 100% LR exact exchange + GPU Sylvester LR-dRPA,
        exact canonical spin-component-scaled SR-MP2 (c_sr_os=0.50, c_sr_ss=0.25), and zero
        unscreened VV10 (LR-dRPA already recovers 100% of asymptotic C6 on Ar2).

        On d/f-block transition metals, warm_start="auto" and stability_check="auto" enable
        Fermi-smeared semilocal warm-start, ROKS->UKS variational guarding, and GPU orbital-Hessian
        stability descent with coarse-grid Newton micro-iterations at zero overhead on main-group HCNO.
        Pass kappa=1.45 for small-gap multireference organometallics (e.g. Fe(CO)5).
        Pass sr_corr="sr_pbe" to omit the local UEG beyond-dRPA term (Goll, Werner & Stoll,
        PCCP 7, 3917 (2005)), removing its diffuse-anion tail penalty on G21EA and avoiding
        beyond-dRPA double-counting with xring="sosex"|"axk" (note: default sr_corr="drpa"
        remains optimal on covalent GMTKN55 subsets such as DARC/BHPERI).

        References:
        - Iikura, Tsuneda, Yanai & Hirao, J. Chem. Phys. 115, 3540 (2001) (ITYH SR attenuation).
        - Furness et al., J. Phys. Chem. Lett. 11, 8208 (2020) (r²SCAN).
        - Eshuis, Yarkony & Furche, J. Chem. Phys. 132, 234114 (2010) (RI-dRPA Sylvester).
        - Ren et al., PRB 88, 035120 (2013) (semi-canonical rSE).
        - Lee & Head-Gordon, JCTC 14, 5203 (2018) (kappa-regularized MP2).
        - Rappoport & Furche, J. Chem. Phys. 133, 134105 (2010) (diffuse def2-*d RI-fit bases).
        """
        kw = dict(cls._V4_DEFAULTS)
        if c_sr_ss is not None:
            kw["c_sr_ss"] = float(c_sr_ss)
        if vv10_scale is not None:
            kw["vv10_scale"] = float(vv10_scale)
        if auxbasis is not None:
            kw["auxbasis"] = auxbasis
        if grid_level is not None:
            kw["grid_level"] = int(grid_level)
        if xring is not None:
            kw["xring"] = str(xring)
        if sr_corr is not None:
            kw["sr_corr"] = str(sr_corr)
        if lr_compress is not None:
            kw["lr_compress"] = float(lr_compress)
        if nomega is not None:
            kw["nomega"] = int(nomega)
        if auxbasis_corr == "auto":
            bname = mol.basis.lower() if isinstance(mol.basis, str) else ""
            kw["auxbasis_corr"] = cls._RIFIT_MAP.get(bname)
        else:
            kw["auxbasis_corr"] = auxbasis_corr
        return cls(
            mol, **kw, kappa=kappa, sigma2=sigma2, reg_mode=reg_mode, rpa_f32=rpa_f32,
            coarse_grid_level=coarse_grid_level,
            single_switch=single_switch, conv_tol=conv_tol, conv_tol_grad=conv_tol_grad,
            max_cycle=max_cycle, unrestricted=unrestricted, restricted_open=restricted_open,
            scf_solver=scf_solver, warm_start=warm_start, stability_check=stability_check,
            solvent=solvent, embedding=embedding, verbose=verbose, gpus=gpus, response_gpus=response_gpus,
        )

    _V6_DEFAULTS = dict(
        omega=0.42, a_lr_scf=1.0, a_sr_scf=0.5, a_sr=0.5, sr_x="r2scan_ityh", sr_corr="sosex",
        c_sr_scale=0.5, c_sr_os=0.50, c_sr_ss=0.25, sr_mp2_mode="sr_cross", mp2_exact=True,
        sigma2=4.0, reg_mode="sigma2_p1", kappa=0.0,
        corr_orbitals="scf", rse_mode="resum", frozen_core=True,
        lr_compress=1.0e-6, lr_prune=0.0, lindep_lr=1.0e-9,
        auxbasis="def2-universal-jkfit", grid_level=3, nomega=20, xring="sosex",
        vv10_scale=0.0, vv10_b=15.0, vv10_c=0.0093, vv10_grid_level=1,
    )

    @classmethod
    def v6(cls, mol, *, sigma2: float | None = None, kappa: float = 0.0, reg_mode: str = "auto",
           c_sr_os: float | None = None, c_sr_ss: float | None = None,
           vv10_scale: float | None = None, auxbasis_corr="auto",
           xring: str | None = None, sr_corr: str | None = None, rse_mode: str | None = None,
           lr_compress: float | None = None, nomega: int | None = None,
           rpa_f32: bool = True, coarse_grid_level: int | None = 0,
           single_switch: float | None = 3.0e-6, conv_tol: float = 1.0e-9,
           conv_tol_grad: float | None = None, max_cycle: int = 80,
           unrestricted: bool | None = None, restricted_open: bool = False,
           scf_solver: str = "auto", warm_start: str = "auto",
           stability_check: str | bool = "auto", solvent=None, embedding=None,
           auxbasis=None, grid_level: int | None = None,
           verbose: bool = False, gpus=None, response_gpus=None):
        """TenXC v6 molecular preset: unified beyond-dRPA (LR-AC-SOSEX + non-negative eta_SOSEX),
        sigma^2-regularized SR-MP2 (Shee et al., JPCL 12, 12084 (2021)), resummed rSE(inf)
        (Ren et al., PRB 88, 035120 (2013)), and fused low-rank GPU correlation."""
        kw = dict(cls._V6_DEFAULTS)
        if sigma2 is not None:
            kw["sigma2"] = float(sigma2)
        elif kappa > 0.0 and reg_mode == "auto":
            kw["sigma2"] = 0.0
        kw["kappa"] = float(kappa)
        if reg_mode != "auto":
            kw["reg_mode"] = str(reg_mode)
        elif kw["kappa"] > 0.0:
            kw["reg_mode"] = "kappa"
        if c_sr_os is not None:
            kw["c_sr_os"] = float(c_sr_os)
        if c_sr_ss is not None:
            kw["c_sr_ss"] = float(c_sr_ss)
        if vv10_scale is not None:
            kw["vv10_scale"] = float(vv10_scale)
        if auxbasis is not None:
            kw["auxbasis"] = auxbasis
        if grid_level is not None:
            kw["grid_level"] = int(grid_level)
        if xring is not None:
            kw["xring"] = str(xring)
        if sr_corr is not None:
            kw["sr_corr"] = str(sr_corr)
        if rse_mode is not None:
            kw["rse_mode"] = str(rse_mode)
        if lr_compress is not None:
            kw["lr_compress"] = float(lr_compress)
        if nomega is not None:
            kw["nomega"] = int(nomega)
        if auxbasis_corr == "auto":
            bname = mol.basis.lower() if isinstance(mol.basis, str) else ""
            kw["auxbasis_corr"] = cls._RIFIT_MAP.get(bname)
        else:
            kw["auxbasis_corr"] = auxbasis_corr
        return cls(
            mol, **kw, rpa_f32=rpa_f32, coarse_grid_level=coarse_grid_level,
            single_switch=single_switch, conv_tol=conv_tol, conv_tol_grad=conv_tol_grad,
            max_cycle=max_cycle, unrestricted=unrestricted, restricted_open=restricted_open,
            scf_solver=scf_solver, warm_start=warm_start, stability_check=stability_check,
            solvent=solvent, embedding=embedding, verbose=verbose, gpus=gpus, response_gpus=response_gpus,
        )

    @classmethod
    def screened(cls, mol, *, rpa_f32=True, coarse_grid_level=0, single_switch=.01,
                 conv_tol=1.e-9, conv_tol_grad=None, max_cycle=80, verbose=False, response_gpus=None):
        """Experimental closed-shell energy preset, evaluated on def2-TZVP (basis supplied by mol).

        Uses sr-r²SCAN, μ=.42, full LR and zero SR exact exchange in SCF, then 50% SR
        exchange and correlation in the target. On the same orbitals use t=.75 LR dRPA
        (response scaled by t, energy divided by t²), fixed fitted LR uniform-gas shift
        ``e_c_ueg`` and ``e_c_pure_sr`` = −.125 OS(erfc), in addition to ``e_c_sr_os``
        = .5 [OS(full)−OS(LR)]. These post-SCF terms do not enter the singles Fock.
        Frozen core for dRPA/OS; 20 frequency nodes, 10 Laplace nodes, level 3 grid,
        universal JK fit, LR pruning at 1e−6. No rings, κ, hook, or open shells.

        Set coarse_grid_level and single_switch to None for fine-grid double SCF;
        rpa_f32=False requests double correlation products. Convergence tolerances
        and iteration limit are as in TenXC. Finite fits and quadratures, no total
        uniform-gas identity, no post-SCF gradients. The extra erfc fit replaces
        the LR fit after correlation, including on repeated calls to kernel().
        """
        if mol.spin != 0 or mol.nelectron < 2:
            raise ValueError("TenXC.screened requires a closed-shell molecule")
        tx = cls(mol, **cls._SCREENED, rpa_f32=rpa_f32, coarse_grid_level=coarse_grid_level,
                 single_switch=single_switch, conv_tol=conv_tol, conv_tol_grad=conv_tol_grad,
                 max_cycle=max_cycle, verbose=verbose, response_gpus=response_gpus)
        tx._screened = True
        return tx

    def __init__(self, mol, omega: float = 0.42, a_lr_scf: float = 1.0, sr_corr: str = "drpa",
                 sr_x: str = "chg", a_sr: float = 0.0, a_sr_scf: float | None = None,
                 c_sr_scale: float = 1.0, c_sr_os: float = 0.0, c_sr_ss: float = 0.0, sr_mp2_mode: str = "sr",
                 kappa: float = 0.0, sigma2: float = 0.0, reg_mode: str = "auto",
                 n_laplace: int = 10, mp2_exact: bool = False,
                 frozen_core: bool = False, ncore: int | None = None,
                 lr_compress: float = 0.0, lr_prune: float = 0.0, rpa_ozaki_slices: int = 0,
                 rpa_f32: bool = False,
                 auxbasis="def2-universal-jkfit", auxbasis_lr=None, auxbasis_corr=None, auto_etb: bool = True,
                 grid_level: int = 3,
                 conv_tol: float = 1e-9, conv_tol_grad: float | None = None, max_cycle: int = 80,
                 coarse_grid_level: int | None = None, coarse_switch: float = 1e-2,
                 single_switch: float | None = None, nomega: int = 24, xring: str = "none",
                 corr_orbitals: str = "scf", rse_mode: str = "pt2",
                 unrestricted: bool | None = None, restricted_open: bool = False,
                 level_shift: float = 0.0, scf_solver: str = "auto",
                 warm_start: str = "auto", stability_check: str | bool = "auto",
                 max_stability_follow: int = 5,
                 vv10_scale: float = 0.0, vv10_b: float = 6.0, vv10_c: float = 0.0093, vv10_grid_level: int = 1,
                 lindep_lr: float = 1e-9, neural_xc_hook=None, solvent=None, embedding=None,
                 verbose: bool = False, *, gpus=None, response_gpus=None):
        if sr_corr not in ("drpa", "sr_pbe", "sosex", "axk", "drpa_damp"):
            raise ValueError(f"sr_corr must be one of ('drpa', 'sr_pbe', 'sosex', 'axk', 'drpa_damp'), got {sr_corr}")
        if sr_x not in ("chg", "hjs", "r2scan", "r2scan_ityh"):
            raise ValueError(f"sr_x must be 'chg', 'hjs', 'r2scan', or 'r2scan_ityh', got {sr_x}")
        if sr_corr in ("sosex", "axk", "drpa_damp") and sr_x != "r2scan_ityh":
            raise ValueError(f"sr_corr='{sr_corr}' requires sr_x='r2scan_ityh', got sr_x='{sr_x}'")
        if sr_mp2_mode not in ("sr", "sr_cross"):
            raise ValueError(f"sr_mp2_mode must be 'sr' or 'sr_cross', got {sr_mp2_mode}")
        if xring not in self._XRING_MODES:
            raise ValueError(f"xring must be one of {list(self._XRING_MODES)}, got {xring}")
        if corr_orbitals not in ("scf", "semicanonical"):
            raise ValueError(f"corr_orbitals must be 'scf' or 'semicanonical', got {corr_orbitals}")
        if rse_mode not in ("pt2", "resum"):
            raise ValueError(f"rse_mode must be 'pt2' or 'resum', got {rse_mode}")
        if reg_mode not in ("auto", "none", "kappa", "sigma2_p1", "sigma2_p2"):
            raise ValueError(f"reg_mode must be one of ('auto', 'none', 'kappa', 'sigma2_p1', 'sigma2_p2'), got {reg_mode}")
        if scf_solver not in ("auto", "diis", "newton"):
            raise ValueError(f"scf_solver must be 'auto', 'diis', or 'newton', got {scf_solver}")
        if warm_start not in ("auto", "semilocal", "none"):
            raise ValueError(f"warm_start must be 'auto', 'semilocal', or 'none', got {warm_start}")
        if stability_check not in ("auto", True, False):
            raise ValueError(f"stability_check must be 'auto', True, or False, got {stability_check}")
        self.mol = mol
        self.omega = float(omega)
        # Omega=0 denotes the full Coulomb tensor in DensityFit, not a vanishing LR interaction.
        if not 0.0 < self.omega < np.inf:
            raise ValueError("TenXC requires finite omega > 0; use DensityFit.vxc for full-range XC")
        if max_cycle < 1 or nomega < 1:
            raise ValueError("max_cycle and nomega must be positive")
        if not 0 <= a_lr_scf <= 1 or not 0 <= a_sr <= 1 or (a_sr_scf is not None and not 0 <= a_sr_scf <= 1):
            raise ValueError("exchange fractions must lie in [0, 1]")
        self.a_lr_scf = float(a_lr_scf)
        self.sr_corr = sr_corr
        self.sr_x = sr_x
        self.a_sr = float(a_sr)
        self.a_sr_scf = self.a_sr if a_sr_scf is None else float(a_sr_scf)
        self.c_sr_scale = float(c_sr_scale)
        self.c_sr_os = float(c_sr_os)
        self.c_sr_ss = float(c_sr_ss)
        self.sr_mp2_mode = sr_mp2_mode
        self.kappa = float(kappa)
        self.sigma2 = float(sigma2)
        self.reg_mode = str(reg_mode)
        if self.kappa < 0.0 or self.sigma2 < 0.0:
            raise ValueError("kappa and sigma2 must be non-negative")
        if self.kappa > 0.0 and self.sigma2 > 0.0:
            raise ValueError("cannot specify both kappa > 0 and sigma2 > 0 simultaneously")
        if self.reg_mode == "auto":
            if self.sigma2 > 0.0:
                self._reg_kind, self._reg_param = 2, self.sigma2
            elif self.kappa > 0.0:
                self._reg_kind, self._reg_param = 1, self.kappa
            else:
                self._reg_kind, self._reg_param = 0, 0.0
        elif self.reg_mode == "none":
            self._reg_kind, self._reg_param = 0, 0.0
        elif self.reg_mode == "kappa":
            self._reg_kind, self._reg_param = (1, self.kappa) if self.kappa > 0.0 else (0, 0.0)
        elif self.reg_mode == "sigma2_p1":
            self._reg_kind, self._reg_param = (2, self.sigma2) if self.sigma2 > 0.0 else (0, 0.0)
        else:
            self._reg_kind, self._reg_param = (3, self.sigma2) if self.sigma2 > 0.0 else (0, 0.0)
        self.n_laplace = int(n_laplace)
        self.mp2_exact = bool(mp2_exact or (self.c_sr_ss != 0.0) or (self._reg_kind in (2, 3)))
        self.frozen_core = bool(frozen_core)
        self.ncore = None if ncore is None else int(ncore)
        self.lr_compress = float(lr_compress)
        self.lr_prune = float(lr_prune)
        self.rpa_ozaki_slices = int(rpa_ozaki_slices)
        self.rpa_f32 = bool(rpa_f32)
        if sr_x == "r2scan":
            self.sr_kind = "sr_r2scan_drpa" if sr_corr == "drpa" else "sr_r2scan"
        elif sr_x == "r2scan_ityh":
            self.sr_kind = {
                "drpa": "sr_r2scan_ityh_drpa",
                "sr_pbe": "sr_r2scan_ityh",
                "sosex": "sr_r2scan_ityh_sosex",
                "axk": "sr_r2scan_ityh_axk",
                "drpa_damp": "sr_r2scan_ityh_drpa_damp",
            }[sr_corr]
        elif sr_x == "hjs":
            self.sr_kind = "sr_hjs_drpa" if sr_corr == "drpa" else "sr_hjs"
        else:
            self.sr_kind = "sr_pbe_drpa" if sr_corr == "drpa" else "sr_pbe"
        self.auxbasis = auxbasis
        self.auxbasis_lr = auxbasis if auxbasis_lr is None else auxbasis_lr
        self.auxbasis_corr = auxbasis_corr
        self.auto_etb = bool(auto_etb)
        self.grid_level = grid_level
        self.conv_tol = conv_tol
        self.conv_tol_grad = conv_tol_grad if conv_tol_grad is not None else np.sqrt(conv_tol)
        self.max_cycle = max_cycle
        self.coarse_grid_level = coarse_grid_level
        self.coarse_switch = coarse_switch
        self.single_switch = single_switch
        self.nomega = int(nomega)
        self.xring = xring
        self.corr_orbitals = corr_orbitals
        self.rse_mode = rse_mode
        self.restricted_open = bool(restricted_open)
        self.unrestricted = (bool(mol.spin != 0) if unrestricted is None else bool(unrestricted)) or self.restricted_open
        self.level_shift = float(level_shift)
        self.scf_solver = scf_solver
        self.warm_start = warm_start
        self.stability_check = stability_check
        self.max_stability_follow = int(max_stability_follow)
        self.vv10_scale = float(vv10_scale)
        self.vv10_b = float(vv10_b)
        self.vv10_c = float(vv10_c)
        self.vv10_grid_level = int(vv10_grid_level)
        self.e_c_vv10 = 0.0
        self.scf_stable: bool | None = None
        self.stability_follows: int = 0
        self.lindep_lr = lindep_lr
        self.neural_xc_hook = neural_xc_hook
        self.solvent = solvent
        self.embedding = embedding
        self.verbose = verbose
        self.s2 = 0.0
        self.s2_ideal = 0.0

        self.gpus = None
        if gpus is not None:
            from .gto_mgpu import parse_gpus
            self.gpus = tuple(parse_gpus(gpus))
            if response_gpus is None and len(self.gpus) > 1:
                response_gpus = self.gpus
        self.response_gpus = None
        self.response_layout = {}
        if response_gpus is not None:
            from .gto_mgpu import parse_gpus

            self.response_gpus = tuple(parse_gpus(response_gpus))
            if not 1 <= len(self.response_gpus) <= min(1024, self.nomega):
                raise ValueError("response_gpus requires at least one frequency node per rank and 1..1024 ranks")
            if self.rpa_ozaki_slices and self.rpa_f32:
                raise ValueError("cannot specify both custom Ozaki slices and rpa_f32=True")
        self._kref = self._kref_j = self._vref = None
        self._kref_pending = self._kref_j_pending = self._vref_pending = False
        self._kref_uks = self._vref_uks = None
        self._kref_uks_pending = self._vref_uks_pending = False
        self.timings: dict[str, float] = {}
        self._screened = False
        self.used_thc = False
        self.e_c_ueg = self.e_c_pure_sr = 0.0
        self.converged = False
        self.e_scf = 0.0
        self.e_tot = 0.0
        self.e_x_lr_hf = 0.0
        self.e_x_sr_hf = 0.0
        self.e_c_drpa = 0.0
        self.e_c_xring = 0.0
        self.e_c_sr_os = 0.0
        self.e_c_sr_ss = 0.0
        self.e_c_os_lr = 0.0
        self.e_c_ss_lr = 0.0
        self.e_c_os_full = 0.0
        self.e_c_ss_full = 0.0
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

        # Auto-switch auxbasis to etb when overlap conditioning is poor (Lesson 4), unless disabled
        s_eig_min = float(np.linalg.eigvalsh(self.s).min())
        if self._screened and s_eig_min < 1e-7:
            raise ValueError("TenXC.screened does not support switching to an even-tempered fit")
        aux_j = "etb" if (self.auto_etb and s_eig_min < 1e-7 and self.auxbasis != "etb") else self.auxbasis
        aux_lr = "etb" if (self.auto_etb and s_eig_min < 1e-7 and self.auxbasis_lr != "etb") else self.auxbasis_lr
        self.auxmol_j = self._make_auxmol(aux_j)
        self.auxmol = self.auxmol_j
        self.auxmol_sr = self._make_auxmol(aux_lr)
        self.auxmol_lr = prune_auxmol_lr(self.auxmol_sr, self.omega, self.lr_prune)
        self.auxmol_corr = self._make_auxmol(self.auxbasis_corr) if self.auxbasis_corr is not None else None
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
        # An empty selection uses the current device without inheriting GTO placement defaults.
        u_j, _, room_cap_j = self._scf_fit_budget()
        self.fit_j = DensityFit(self.mol, self.auxmol_j, fit_method="dense", gpus=self._fit_gpus,
                                _require_stored=True, _need_cubic=False, _room_cap=room_cap_j, _unpack_mb=u_j)
        t2 = time.perf_counter()
        self._build_lr()
        t3 = time.perf_counter()

        self._on_grid = None
        if self.mol.nelectron > 1:
            self._use_grid(self.coarse_grids or self.grids)
        if self.solvent is not None:
            self.solvent.bind(self)
        if self.embedding is not None:
            self.embedding.bind(self)
        t4 = time.perf_counter()
        self.timings.update(
            grid_setup=t1 - t0,
            df_j_build=t2 - t1,
            df_lr_build=t3 - t2,
            grid_upload=t4 - t3,
        )
        return self

    @property
    def fit(self):
        """Alias for fit_j so implicit solvent and embedding hooks interoperate with TenXC."""
        return getattr(self, "fit_j", None)

    @property
    def _fit_gpus(self):
        if self.gpus is not None and len(self.gpus) > 0:
            return self.gpus
        return self.response_gpus[:1] if self.response_gpus is not None else ()

    def _scf_fit_budget(self):
        """Return (unpack_j, unpack_lr, room_cap_j) so fit_j and fit_lr coexist device-resident."""
        nao = int(self.mol.nao)
        u_j = 512 if (self.auxmol_corr is not None or nao >= 400) else None
        # Keep fit_lr at default 1024 MiB unpack (shrinking dynamically only if room is tight):
        # build_df_compressed needs >=1024 MiB workspace so Ozaki INT8 GEMM stays engaged (18x faster).
        u_lr = None
        room_cap_j = None
        gpus = self._fit_gpus
        if len(gpus) <= 1 and nao >= 300:
            import ctypes
            from ._lib import lib
            from .gto import _screened_fit_pairs, shells_from_mol

            gpu = gpus[0] if gpus else -1
            free, total = ctypes.c_double(), ctypes.c_double()
            if lib().ldft_gpu_mem_info_on(gpu, ctypes.byref(free), ctypes.byref(total)) == 0:
                gib = 1 << 30
                room = int((free.value - max(1.0, 0.1 * total.value)) * gib)
                naux_lr_raw = int(self.auxmol_lr.nao)
                naux_lr_est = int(np.ceil(0.70 * naux_lr_raw)) if self.lr_compress > 0.0 else naux_lr_raw
                si, sd, e, c = shells_from_mol(self.mol)
                _, ad, _, _ = shells_from_mol(self.auxmol_lr)
                np_res, _ = _screened_fit_pairs(self.mol, si, sd, e, c, ad, naux_lr_est)
                b_lr_est = 8 * np_res * naux_lr_est
                u_lr_b = 1024 << 20
                est_lr_arena = (
                    b_lr_est + 3 * min(u_lr_b, 8 * naux_lr_est * nao * nao)
                    + 8 * naux_lr_est * naux_lr_raw + 700_000_000
                )
                if room > est_lr_arena + (1 << 30):
                    room_cap_j = room - est_lr_arena
        return u_j, u_lr, room_cap_j

    def _build_lr(self):
        from .gto import DensityFit
        self.fit_lr = DensityFit(self.mol, self.auxmol_lr, fit_method="dense", gpus=self._fit_gpus, omega=self.omega,
                                 lindep=self.lindep_lr, grid_gib=0.0, compress=self.lr_compress, _require_stored=True,
                                 _need_cubic=False)

    def _ensure_scf_fits(self):
        """Ensure fit_j, fit_lr, and the fine XC grid are resident on GPU (rebuilding if freed after correlation)."""
        from .gto import DensityFit
        if not hasattr(self, "fit_j") or self.fit_j is None:
            u_j, _, room_cap_j = self._scf_fit_budget()
            self.fit_j = DensityFit(self.mol, self.auxmol_j, fit_method="dense", gpus=self._fit_gpus,
                                    _require_stored=True, _need_cubic=False, _room_cap=room_cap_j, _unpack_mb=u_j)
            self._on_grid = None
        if not hasattr(self, "fit_lr") or self.fit_lr is None:
            self._build_lr()
        self._use_grid(self.grids)

    def _release_scf_fits(self):
        """Release GPU DensityFit handles and drain pooled device arenas (frees VRAM between molecules)."""
        from ._lib import release_cached_devices
        for name in ("fit_j", "fit_lr"):
            fit = self.__dict__.pop(name, None)
            if fit is not None and hasattr(fit, "close"):
                fit.close()
        self._on_grid = None
        release_cached_devices()

    def _should_use_thc(self, fit_lr, nocc_act: int, nvirt_act: int, *, naux_est: int = 0) -> bool:
        """Decide between Unified AO-LS-THC (O(N^2) VRAM) and exact RI for post-SCF correlation.

        Controlled by ``LOUPDFT_TENXC_THC``:
          - ``"0"`` / ``"off"``: always exact RI.
          - ``"1"`` / ``"on"``: force Unified AO-LS-THC (whenever fit_lr is single-GPU stored dense).
          - ``"auto"`` (default): cost- and VRAM-optimal dispatch — uses exact RI while RI fits in
            < 25% of free GPU memory and its FLOP count is lower than THC (e.g., nao <= ~600), and
            automatically engages O(N^2)-VRAM / O(N^3)-O(N^4) AO-LS-THC whenever RI B_{P,ia} VRAM
            would exceed 25% of free GPU memory or THC's lower asymptotic scaling wins in FLOPs.
        """
        mode = os.environ.get("LOUPDFT_TENXC_THC", "auto").strip().lower() or "auto"
        if mode in ("0", "off", "false", "no"):
            return False
        if mode not in ("auto", "1", "on", "true", "yes"):
            raise ValueError(f"LOUPDFT_TENXC_THC must be 'auto', '0'/'off', or '1'/'on', got {mode!r}")
        xmode = self._XRING_MODES[self.xring]
        eligible = (
            (not self._screened)
            and fit_lr is not None
            and len(fit_lr.gpus) <= 1
            and fit_lr.fit_method == "dense"
            and (not fit_lr.direct)
            and xmode in (0, 1, 2)
        )
        if not eligible:
            return False
        if mode in ("1", "on", "true", "yes"):
            return True
        if self.rpa_ozaki_slices > 0:
            return False
        naux_lr = max(int(getattr(fit_lr, "naux", 0)), int(naux_est))
        naux_full = max(naux_lr, int(getattr(getattr(self, "fit_j", None), "naux", 0)))
        elem_bytes = 4 if self.rpa_f32 else 8
        spin_mult = 2 if self.unrestricted else 1
        bia_bytes = naux_full * int(nocc_act) * int(nvirt_act) * elem_bytes * spin_mult
        if bia_bytes > 0:
            import ctypes
            from ._lib import lib

            gpu = fit_lr.gpus[0] if fit_lr.gpus else -1
            free_gib, total_gib = ctypes.c_double(), ctypes.c_double()
            if lib().ldft_gpu_mem_info_on(gpu, ctypes.byref(free_gib), ctypes.byref(total_gib)) == 0:
                free_bytes = free_gib.value * (1 << 30)
                if free_bytes > 0.0 and bia_bytes > 0.25 * free_bytes:
                    return True
        if (not self.rpa_f32) and nocc_act <= 6:
            return False
        # Wall-time FLOP crossover model calibrated on RTX 4000 Ada (sm_89):
        #   - RI scales O(N^5) (exchange/xring) or O(N^4) (dRPA/OS-MP2)
        #   - THC scales O(N^4) (exchange/xring) or O(N^3) (dRPA/OS-MP2) with N_mu ~ max(6.5*nao, 100*natm)
        nao = int(self.mol.nao)
        natm = int(self.mol.natm)
        nmu_raw = max(6.5 * nao, 100.0 * natm)
        klr = min(nmu_raw, 2.75 * float(naux_lr))
        kfull = min(nmu_raw, 1.65 * float(naux_full))
        no = float(max(1, nocc_act))
        nv = float(max(1, nvirt_act))
        nw = float(max(1, int(self.nomega)))
        has_ss = (abs(float(self.c_sr_ss)) > 0.0)
        if xmode == 0:
            w_ri = nw * no * nv * float(naux_lr * naux_lr) + (
                0.5 * no * no * nv * nv * float(naux_full) if has_ss else 16.0 * no * nv * float(naux_full * naux_full)
            )
            w_thc = (
                4.0 * (klr ** 3)
                + 2.0 * float(nao) * float(naux_lr) * nmu_raw * no
                + nw * (klr * klr * naux_lr + klr * naux_lr * naux_lr)
                + (
                    5.5 * no * nv * (kfull * kfull + klr * klr) + 2.5 * (kfull ** 3)
                    if has_ss
                    else 16.0 * no * nv * float(naux_full * naux_full)
                )
            )
        else:
            w_ri = no * no * nv * nv * (3.5 * float(naux_lr) + (0.5 * float(naux_full) if has_ss else 0.0)) + nw * no * nv * float(naux_lr * naux_lr)
            w_thc = (
                4.5 * no * nv * klr * klr
                + 2.5 * (klr ** 3)
                + (
                    5.5 * no * nv * (kfull * kfull + klr * klr)
                    + 2.5 * (kfull ** 3)
                    + 10.0 * no * nv * float(naux_full * naux_full + naux_lr * naux_lr)
                    if has_ss
                    else 0.0
                )
            )
        return w_thc < w_ri

    def _should_use_df_sigma2_os(self, fit_lr, need_mp2: bool) -> bool:
        """Auto-use O(N^4) DF contour-shifted sigma^2-OS-MP2 when c_sr_ss == 0 and nao >= 325."""
        return (
            need_mp2
            and self.sr_mp2_mode == "sr_cross"
            and self.c_sr_ss == 0.0
            and self._reg_kind in (2, 3)
            and self.mol.nao >= 325
            and (not self._screened)
            and fit_lr is not None
            and len(fit_lr.gpus) <= 1
            and fit_lr.fit_method == "dense"
            and (not fit_lr.direct)
            and self.rpa_ozaki_slices == 0
        )

    def make_rdm1(self):
        """Converged 1-RDM in AO basis: (nao, nao) for closed-shell or (2, nao, nao) for unrestricted/ROKS."""
        if not hasattr(self, "mo_coeff"):
            raise RuntimeError("Run TenXC.kernel() before make_rdm1()")
        nao = self.mol.nao
        if self.unrestricted:
            coa = self.mo_coeff[0][:, self.mo_occ[0] > 0]
            cob = self.mo_coeff[1][:, self.mo_occ[1] > 0]
            dm_a = coa @ coa.T if coa.shape[1] > 0 else np.zeros((nao, nao), dtype=float)
            dm_b = cob @ cob.T if cob.shape[1] > 0 else np.zeros((nao, nao), dtype=float)
            return np.stack([dm_a, dm_b])
        co = self.mo_coeff[:, self.mo_occ > 0]
        return 2.0 * (co @ co.T) if co.shape[1] > 0 else np.zeros((nao, nao), dtype=float)

    def giao_shielding(self, *, correlated: bool = False, current_response: bool | None = None, **kwargs):
        """GPU GIAO NMR shielding tensors (natm, 3, 3) ppm using the converged TenXC orbitals.

        correlated : bool
            When True (closed-shell or unrestricted UKS TenXC), computes the exact analytic correlated
            GIAO shielding including post-SCF LR-dRPA + SR-OS/SS-MP2 magnetic response and Z-vector
            orbital relaxation (Gauss 1993; Burow et al. 2014; Stoychev et al. 2018).
            When False (default, supports closed-shell, UKS, and C-PCM/embedding), evaluates the
            GKS GIAO shielding.
        current_response : bool or None
            Dobson (1993) / Holzer-Franzke (2022) c-mGGA paramagnetic current-density response.
            Defaults to False when correlated=True (post-SCF correlation provides the many-body
            current response) and True when correlated=False (c-TenXC-GKS).
        """
        if not hasattr(self, "mo_coeff"):
            raise RuntimeError("Run TenXC.kernel() before giao_shielding()")
        had_fits = getattr(self, "fit_j", None) is not None or getattr(self, "fit_lr", None) is not None
        try:
            if correlated:
                cur = False if current_response is None else bool(current_response)
                if self.unrestricted or self.mol.spin != 0:
                    from .tenxc_nmr_uks import giao_shielding_correlated_uks
                    return giao_shielding_correlated_uks(self, current_response=cur, **kwargs)
                from .tenxc_nmr import giao_shielding_correlated
                return giao_shielding_correlated(self, current_response=cur, **kwargs)
            from .molecular_nmr import giao_shielding
            cur = True if current_response is None else bool(current_response)
            return giao_shielding(self, current_response=cur, **kwargs)
        finally:
            if not had_fits:
                self._release_scf_fits()

    def hyperfine_coupling(self, isotopes=None, correlated: bool = False, **kwargs):
        """Non-relativistic / scalar-ECP Fermi-contact and spin-dipole hyperfine tensors (open-shell TenXC).

        When correlated=True, uses the exact UKS relaxed correlated 1-RDM (GKS + LR-dRPA + SR-OS/SS-MP2
        with spin-coupled real Z-vector; Neese, JCP 118, 3939 (2003); Kossmann & Neese, JCTC 6, 2325 (2010)).
        """
        if not hasattr(self, "mo_coeff"):
            raise RuntimeError("Run TenXC.kernel() before hyperfine_coupling()")
        if correlated:
            had_fits = getattr(self, "fit_j", None) is not None or getattr(self, "fit_lr", None) is not None
            try:
                from .tenxc_nmr_uks import correlated_hyperfine_coupling
                return correlated_hyperfine_coupling(self, isotopes=isotopes, **kwargs)
            finally:
                if not had_fits:
                    self._release_scf_fits()
        from .molecular_nmr import hyperfine_coupling
        return hyperfine_coupling(self, isotopes=isotopes)

    def pnmr_shielding(self, temperature: float = 298.15, g_tensor=None, isotopes=None,
                       current_response: bool | None = None, correlated: bool = False, **giao_kwargs):
        """Total paramagnetic Curie NMR shielding (sigma_orb + sigma_fc + sigma_sd) for open-shell TenXC.

        When correlated=True, combines exact analytic UKS correlated GIAO orbital shielding with relaxed
        correlated Fermi-contact and spin-dipole hyperfine shielding (current_response defaults to False).
        """
        if not hasattr(self, "mo_coeff"):
            raise RuntimeError("Run TenXC.kernel() before pnmr_shielding()")
        if correlated:
            had_fits = getattr(self, "fit_j", None) is not None or getattr(self, "fit_lr", None) is not None
            try:
                from .tenxc_nmr_uks import pnmr_shielding_correlated
                cur = False if current_response is None else bool(current_response)
                return pnmr_shielding_correlated(
                    self, temperature=temperature, g_tensor=g_tensor, isotopes=isotopes,
                    current_response=cur, **giao_kwargs,
                )
            finally:
                if not had_fits:
                    self._release_scf_fits()
        from .molecular_nmr import pnmr_shielding
        cur = True if current_response is None else bool(current_response)
        return pnmr_shielding(self, temperature=temperature, g_tensor=g_tensor, isotopes=isotopes,
                              current_response=cur, **giao_kwargs)

    def nuc_grad_scf(self, timings=None, return_mm: bool = False):
        """Tier-1 exact analytic GPU nuclear gradient (natm, 3) Ha/Bohr of TenXC GKS-SCF energy `self.e_scf`."""
        from .tenxc_grad import nuc_grad_scf
        return nuc_grad_scf(self, timings=timings, return_mm=return_mm)

    def nuc_grad(self, *, correlated: bool = True, **kwargs):
        """Exact analytic GPU nuclear gradient (natm, 3) Ha/Bohr of TenXC (Tier-1 SCF or Tier-2 correlated)."""
        if not correlated:
            return self.nuc_grad_scf(**kwargs)
        from .tenxc_grad import nuc_grad_correlated
        return nuc_grad_correlated(self, **kwargs)

    def _lr_sl_exchange(self, factors):
        # CAM: (1-a_sr) X_sr + (1-a_lr) (X_full-X_sr), independent of the SR fraction.
        kind = "r2scan" if self.sr_x in ("r2scan", "r2scan_ityh") else "pbe"
        e, _, v = self.fit_j.vxc(None, kind, 1.0, 0.0, factors=factors)
        es, _, vs = self.fit_j.vxc(None, self.sr_kind, 1.0, 0.0, factors=factors, omega=self.omega)
        return e - es, v - vs

    def _eval_vv10(self, factors):
        """Evaluate scaled GPU VV10 nonlocal dispersion energy on the dedicated NLC grid."""
        if self.vv10_scale == 0.0:
            self.e_c_vv10 = 0.0
            return 0.0
        from pyscf import dft
        if not hasattr(self, "vv10_grids") or self.vv10_grids is None:
            g = dft.gen_grid.Grids(self.mol)
            g.level = self.vv10_grid_level
            g.build()
            self.vv10_grids = g
        prev = self._on_grid
        try:
            self._use_grid(self.vv10_grids)
            ec_raw, _, _ = self.fit_j.vv10(b=self.vv10_b, c=self.vv10_c, factors=factors)
        finally:
            if prev is not None:
                self._use_grid(prev)
        self.e_c_vv10 = self.vv10_scale * float(ec_raw)
        return self.e_c_vv10

    def _use_grid(self, g):
        if self._on_grid is not g:
            self.fit_j.set_grid(g.coords, g.weights)
            self._on_grid = g

    def _diag(self, f):
        if self.mol.nao >= 200 and os.environ.get("LOUPDFT_GTO_GPU_EIGH", "1") != "0":
            return self.fit_j.eigh(0.5 * (f + f.T), self.s)
        from scipy.linalg import eigh
        return eigh(0.5 * (f + f.T), self.s)

    def _veff_closed(self, co, return_parts: bool = False, save_ref: bool = False):
        """Effective potential and 2e+XC energy for closed-shell D = co co^T (where co = sqrt(2) C_occ)."""
        dm = co @ co.T
        j = self.fit_j.get_j(dm)
        e_j = 0.5 * float(np.einsum("ij,ji->", dm, j))
        veff = j.copy()

        # Short-range exchange (scaled by 1 - a_sr_scf) + sr correlation (scaled by c_sr_scale) on GPU grid
        a_sr_s = self.a_sr_scf
        xs_sr = 1.0 - a_sr_s
        vref_mode = 0
        v_factors = co
        if save_ref or (self._vref_pending and not return_parts):
            vref_mode = 1
        elif self._vref is not None and not return_parts and co.shape == self._vref[1].shape:
            cr = self._vref[1]
            w_p, _, vt_p = np.linalg.svd(co.T @ self.s @ cr)
            ca = co @ (w_p @ vt_p)
            vref_mode = 3
            v_factors = (ca - cr, ca + cr)
        self.fit_j.set_xc_mode(vref_mode)
        try:
            e_sr, nel, v_sr = self.fit_j.vxc(None, self.sr_kind, xs_sr, self.c_sr_scale, factors=v_factors, omega=self.omega)
        finally:
            self.fit_j.set_xc_mode(0)
        if vref_mode == 1:
            self._vref, self._vref_pending = (v_sr.copy(), co.copy()), False
        elif vref_mode == 3:
            v_sr = self._vref[0] + v_sr
        veff += v_sr
        e_xc = e_sr
        if self.a_lr_scf < 1.0:
            e_sl, v_sl = self._lr_sl_exchange(co)
            veff += (1.0 - self.a_lr_scf) * v_sl
            e_xc += (1.0 - self.a_lr_scf) * e_sl

        # CAM exact exchange: a_sr_scf * K_sr + a_lr * K_lr = a_sr_scf * K(0) + (a_lr - a_sr_scf) * K(omega)
        k_full = None
        e_k_full = 0.0
        if a_sr_s != 0.0:
            k_full = self._get_k_factors_chunked(self.fit_j, co) if return_parts else self._k_j_of(co)
            e_k_full = -0.25 * float(np.einsum("ij,ji->", dm, k_full))
            veff -= 0.5 * a_sr_s * k_full

        w_klr_scf = (self.a_lr_scf - a_sr_s) if a_sr_s != 0.0 else self.a_lr_scf
        k_lr = None
        e_k_lr = 0.0
        if w_klr_scf != 0.0 or return_parts:
            k_lr = self._get_k_factors_chunked(self.fit_lr, co) if return_parts else self._k_lr_of(co)
            e_k_lr = -0.25 * float(np.einsum("ij,ji->", dm, k_lr))
            if w_klr_scf != 0.0:
                veff -= 0.5 * w_klr_scf * k_lr

        e_nl, v_nl = 0.0, None
        if self.neural_xc_hook is not None:
            e_nl, v_nl = self.neural_xc_hook(dm, self._on_grid)
            veff += v_nl
            e_xc += e_nl

        e_solv, v_solv = 0.0, None
        if self.solvent is not None:
            es, vs = self.solvent.energy_vmat(dm, is_final=return_parts)
            v_solv = np.asarray(vs, dtype=np.float64)
            veff += v_solv
            e_solv += float(es)
        if self.embedding is not None:
            ee, ve = self.embedding.energy_vmat(dm, is_final=return_parts)
            ve = np.asarray(ve, dtype=np.float64)
            veff += ve
            v_solv = ve if v_solv is None else (v_solv + ve)
            e_solv += float(ee)

        e_tot_2e = e_j + a_sr_s * e_k_full + w_klr_scf * e_k_lr + e_xc + e_solv
        self.nelec_grid = nel
        if return_parts:
            return veff, e_tot_2e, {
                "j": j, "k_lr": k_lr, "k_full": k_full, "v_sr": v_sr,
                "e_j": e_j, "e_k_lr": e_k_lr, "e_k_full": e_k_full, "e_sr": e_sr,
                "e_nl": e_nl, "v_nl": v_nl, "e_solv": e_solv, "v_solv": v_solv,
            }
        return veff, e_tot_2e

    def _get_k_factors_chunked(self, fit, x, y=None, max_cols: int | None = None):
        """Compute K[X Y^T] with bounded column blocks so high-rank factors never exhaust the GPU arena."""
        ncol = x.shape[1]
        if ncol == 0:
            return np.zeros((self.mol.nao, self.mol.nao), dtype=float)
        if max_cols is None:
            if self.unrestricted:
                na, nb = self.mol.nelec
                occ_cols = max(1, na, nb)
            else:
                occ_cols = max(1, self.mol.nelectron // 2)
            # Only chunk when a single get_k_factors call exceeds 128 MiB of factor scratch.
            naux = int(getattr(fit, "naux", 0))
            bytes_per_col = max(1, naux * int(self.mol.nao) * 8)
            mem_cols = max(1, (128 << 20) // bytes_per_col)
            max_cols = max(occ_cols, mem_cols)
        if ncol <= max_cols:
            return fit.get_k_factors(x, y)
        acc = np.zeros((self.mol.nao, self.mol.nao), dtype=float)
        for i0 in range(0, ncol, max_cols):
            xi = x[:, i0 : i0 + max_cols]
            yi = None if y is None else y[:, i0 : i0 + max_cols]
            acc += fit.get_k_factors(xi, yi)
        return acc

    def _can_use_k_right(self, fit, ncol: int) -> bool:
        """Reserve permanent device B_P Y right-cache only when it stays well below GPU arena headroom."""
        if getattr(fit, "work_host", False) or getattr(fit, "direct", False):
            return False
        return (int(fit.naux) * int(self.mol.nao) * int(ncol) * 8) <= (256 << 20)

    def _k_j_of(self, co):
        """Full-range exact exchange K(0)(D = co co^T) with optional polar-aligned incremental FP32 updates."""
        if self._kref_j_pending and co.shape[1] == self.mol.nelectron // 2:
            self._kref_j_pending = False
            self.fit_j.set_k_single(False)
            # Only cache B_j co permanently in the bump arena when <= 256 MiB, else stateless factor update.
            use_right = self._can_use_k_right(self.fit_j, co.shape[1])
            if use_right:
                self.fit_j.set_k_right(co)
                k = self.fit_j.get_k_right([co])[0]
            else:
                k = self._get_k_factors_chunked(self.fit_j, co)
            self._kref_j = (co.copy(), k, use_right)
            return k
        if self._kref_j is None or co.shape != self._kref_j[0].shape:
            return self._get_k_factors_chunked(self.fit_j, co)
        cr, kref, use_right = self._kref_j
        w, _, vt = np.linalg.svd(co.T @ self.s @ cr)
        d = co @ (w @ vt) - cr
        self.fit_j.set_k_single(True)
        try:
            m = self.fit_j.get_k_right([d])[0] if use_right else self._get_k_factors_chunked(self.fit_j, d, cr)
            k = kref + m + m.T + self._get_k_factors_chunked(self.fit_j, d)
        finally:
            self.fit_j.set_k_single(False)
        return k

    def _k_lr_of(self, co):
        """Long-range exact exchange K^lr(D = co co^T) with optional polar-aligned incremental FP32 updates."""
        if self._kref_pending and co.shape[1] == self.mol.nelectron // 2:
            self._kref_pending = False
            self.fit_lr.set_k_single(False)
            use_right = self._can_use_k_right(self.fit_lr, co.shape[1])
            if use_right:
                self.fit_lr.set_k_right(co)
                k = self.fit_lr.get_k_right([co])[0]
            else:
                k = self._get_k_factors_chunked(self.fit_lr, co)
            self._kref = (co.copy(), k, use_right)
            return k
        if self._kref is None or co.shape != self._kref[0].shape:
            return self._get_k_factors_chunked(self.fit_lr, co)
        cr, kref, use_right = self._kref
        w, _, vt = np.linalg.svd(co.T @ self.s @ cr)
        d = co @ (w @ vt) - cr
        self.fit_lr.set_k_single(True)
        try:
            m = self.fit_lr.get_k_right([d])[0] if use_right else self._get_k_factors_chunked(self.fit_lr, d, cr)
            k = kref + m + m.T + self._get_k_factors_chunked(self.fit_lr, d)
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
            if self.warm_start == "semilocal" or (self.warm_start == "auto" and _has_d_or_f_metal(self.mol)):
                dm0 = self._semilocal_warm_start_closed(nocc)
            else:
                dm0 = scf.hf.init_guess_by_minao(self.mol)

        self._kref, self._kref_pending = None, False
        self._kref_j, self._kref_j_pending = None, False
        self._vref, self._vref_pending = None, False
        enuc = self.mol.energy_nuc()
        cached_final = None
        if self.scf_solver == "newton":
            e, c = self._run_scf_closed_newton(dm0)
            self.converged = True
            self.cycles = 1
        else:
            w0, u0 = np.linalg.eigh(dm0)
            keep = w0 > 1e-12 * max(w0.max(), 1e-300)
            single = self.single_switch is not None
            self.fit_lr.set_k_single(single)
            self.fit_j.set_k_single(single)
            fp32_fine_iters = 0
            prev_fp32_errn = np.inf
            inc_iters = 0
            prev_inc_errn = np.inf
            diis_shifted = 0
            prev_fp64_errn = np.inf

            def _closed_1cycle_converged(f_mat, c_mat, errn_val):
                # Exact FP64 variational convergence gate: checks both AO commutator and canonical
                # MO Brillouin energy lowering dE ~ 2 * sum |F_ai|^2 / (e_a - e_i) < conv_tol.
                # Disabled when single_switch=None or tight conv_tol < 1e-9 so linear-in-orbital
                # post-SCF correlation energies converge to full tight reference precision.
                if self.single_switch is None or self.conv_tol < 1e-9:
                    return False
                grad_lim = min(self.conv_tol_grad, 1.5e-5)
                if errn_val >= grad_lim:
                    return False
                co_u = c_mat[:, :nocc]
                cv_u = c_mat[:, nocc:]
                if cv_u.shape[1] == 0:
                    return True
                f_oo = co_u.T @ f_mat @ co_u
                f_vv = cv_u.T @ f_mat @ cv_u
                eo_u, uo = np.linalg.eigh(0.5 * (f_oo + f_oo.T))
                ev_u, uv = np.linalg.eigh(0.5 * (f_vv + f_vv.T))
                f_ov = uv.T @ (cv_u.T @ f_mat @ co_u) @ uo
                if float(np.abs(f_ov).max()) >= min(self.conv_tol_grad, 1.0e-5):
                    return False
                gap = np.maximum(ev_u[:, None] - eo_u[None, :], 0.05)
                de_brillouin = 2.0 * float(np.sum((f_ov * f_ov) / gap))
                return de_brillouin < self.conv_tol

            veff0, _ = self._veff_closed(u0[:, keep] * np.sqrt(w0[keep]))
            e, c = self._diag(self.h + veff0)
            diis_f, diis_e = [], []
            e_old = None
            self.converged = False
            for it in range(1, self.max_cycle + 1):
                co = c[:, :nocc] * np.sqrt(2.0)
                dm = co @ co.T
                in_inc = (self._vref is not None or self._kref is not None or self._kref_j is not None)
                exact_now = (not single and self._on_grid is self.grids and not in_inc
                             and not self._vref_pending and not self._kref_pending and not self._kref_j_pending)
                want_parts = exact_now and ((self.a_lr_scf - self.a_sr_scf) != 0.0 or self.a_sr_scf == 0.0)
                if want_parts:
                    veff, e2, parts_now = self._veff_closed(co, return_parts=True)
                else:
                    veff, e2 = self._veff_closed(co)
                    parts_now = None
                f = self.h + veff
                e_tot = float(np.einsum("ij,ji->", dm, self.h)) + e2 + enuc
                err = f @ dm @ self.s - self.s @ dm @ f
                errn = float(np.abs(err).max())
                if self.verbose:
                    print(f"TenXC-SCF {it:3d} E={e_tot:.10f} |[F,D]|={errn:.2e}", flush=True)

                if single and self._on_grid is self.grids:
                    fp32_fine_iters += 1
                to_grid = (self._on_grid is not self.grids) and (errn < self.coarse_switch)
                fp32_stalled = (fp32_fine_iters >= 5 and errn < 2.0e-4 and errn > 0.92 * prev_fp32_errn)
                to_double = single and (self._on_grid is self.grids) and (
                    errn < self.single_switch or fp32_stalled or (fp32_fine_iters >= 14 and errn < 1.0e-3)
                )
                if single and self._on_grid is self.grids:
                    prev_fp32_errn = min(prev_fp32_errn, errn)
                # Incremental FP32 XC/K updates carry ~3e-8 Ha energy jitter on large molecules; drop
                # incremental caches once errn < exact_thr (or after <= 4 polish steps) for final exact FP64.
                if (not single) and (self._on_grid is self.grids) and in_inc:
                    inc_iters += 1
                exact_thr = min(self.conv_tol_grad, 5.0e-6) if self.conv_tol_grad <= 1.0e-4 else self.conv_tol_grad
                inc_stalled = (inc_iters >= 4) or (inc_iters >= 2 and errn > 0.90 * prev_inc_errn)
                to_exact = (not single) and (self._on_grid is self.grids) and in_inc and (errn < exact_thr or inc_stalled)
                if (not single) and (self._on_grid is self.grids) and in_inc:
                    prev_inc_errn = min(prev_inc_errn, errn)
                if to_grid or to_double or to_exact:
                    can_shift_diis = (
                        (not to_grid) and (to_double or to_exact) and len(diis_f) > 0 and errn <= 2.0e-4
                    )
                    f_32, err_32 = (f, err) if can_shift_diis else (None, None)
                    old_diis_f = diis_f[-4:] if can_shift_diis else []
                    old_diis_e = diis_e[-4:] if can_shift_diis else []
                    errn_before = errn
                    if to_grid:
                        self._use_grid(self.grids)
                    entering_double = to_double or (single and errn < self.single_switch and self._on_grid is self.grids)
                    if entering_double:
                        single = False
                        self.fit_lr.set_k_single(False)
                        self.fit_j.set_k_single(False)
                        self._kref, self._kref_pending = None, False
                        self._kref_j, self._kref_j_pending = None, False
                        self._vref, self._vref_pending = None, False
                    if to_exact:
                        self._kref, self._kref_pending = None, False
                        self._kref_j, self._kref_j_pending = None, False
                        self._vref, self._vref_pending = None, False
                        self.fit_lr.set_k_single(False)
                        self.fit_j.set_k_single(False)
                        inc_iters = 0
                        prev_inc_errn = np.inf
                    diis_f, diis_e = [], []
                    diis_shifted = 0
                    prev_fp64_errn = np.inf
                    exact_transition = (not single) and (self._on_grid is self.grids) and (entering_double or to_exact)
                    want_parts_t = exact_transition and ((self.a_lr_scf - self.a_sr_scf) != 0.0 or self.a_sr_scf == 0.0)
                    arm_inc = entering_double and (not to_grid) and (errn_before > 8.0e-6) and (co.shape[1] == nocc)
                    if want_parts_t:
                        veff, e2, parts_t = self._veff_closed(co, return_parts=True, save_ref=arm_inc)
                    else:
                        veff, e2 = self._veff_closed(co, save_ref=arm_inc)
                        parts_t = None
                    f = self.h + veff
                    e_tot = float(np.einsum("ij,ji->", dm, self.h)) + e2 + enuc
                    err = f @ dm @ self.s - self.s @ dm @ f
                    errn = float(np.abs(err).max())
                    if exact_transition and _closed_1cycle_converged(f, c, errn):
                        self._vref = self._kref = self._kref_j = None
                        self.converged = True
                        if parts_t is not None:
                            cached_final = (veff, e2, parts_t, errn)
                        break
                    if arm_inc and errn > 8.0e-6 and parts_t is not None:
                        w_klr_scf = (self.a_lr_scf - self.a_sr_scf) if self.a_sr_scf != 0.0 else self.a_lr_scf
                        if w_klr_scf != 0.0 and parts_t["k_lr"] is not None:
                            self._kref = (co.copy(), parts_t["k_lr"], False)
                        if self.a_sr_scf != 0.0 and parts_t["k_full"] is not None:
                            self._kref_j = (co.copy(), parts_t["k_full"], False)
                        inc_iters = 0
                        prev_inc_errn = errn
                    else:
                        self._vref = self._kref = self._kref_j = None
                    if can_shift_diis and not self._vref_pending and not self._kref_pending and not self._kref_j_pending:
                        # Preserve fine-grid Pulay DIIS subspace across the tiny (~1e-6) FP32->FP64
                        # offset so polish finishes in 1-2 cycles instead of rebuilding DIIS.
                        df = f - f_32
                        d_err = err - err_32
                        diis_f = [fi + df for fi in old_diis_f]
                        diis_e = [ei + d_err for ei in old_diis_e]
                        diis_shifted = len(diis_f)
                        prev_fp64_errn = errn
                    e_old = None
                elif exact_now and (
                    (e_old is not None and abs(e_tot - e_old) < self.conv_tol and errn < self.conv_tol_grad)
                    or _closed_1cycle_converged(f, c, errn)
                ):
                    self.converged = True
                    if parts_now is not None:
                        cached_final = (veff, e2, parts_now, errn)
                    break

                if diis_shifted > 0 and exact_now:
                    n_pure = len(diis_f) - diis_shifted
                    if n_pure >= 3 or (n_pure >= 1 and errn > 0.95 * prev_fp64_errn):
                        diis_f = diis_f[diis_shifted:]
                        diis_e = diis_e[diis_shifted:]
                        diis_shifted = 0
                    else:
                        prev_fp64_errn = min(prev_fp64_errn, errn)

                e_old = e_tot
                diis_f.append(f)
                diis_e.append(err)
                if len(diis_f) > 8:
                    diis_f.pop(0)
                    diis_e.pop(0)
                    if diis_shifted > 0:
                        diis_shifted -= 1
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
            self._kref_j, self._kref_j_pending = None, False
            self._vref, self._vref_pending = None, False
            self._use_grid(self.grids)
            self.cycles = it
            if not self.converged:
                if self.scf_solver == "auto" and self.max_cycle > 1:
                    from pyscf.lib import tag_array
                    if self.verbose:
                        print("TenXC-RKS DIIS did not converge; escalating to GPU CIAH second-order Newton SCF",
                              flush=True)
                    dm_esc = tag_array(c[:, :nocc] @ c[:, :nocc].T * 2.0, mo_coeff=c, mo_occ=occ)
                    e, c = self._run_scf_closed_newton(dm_esc)
                    self.converged = True
                else:
                    raise RuntimeError(f"TenXC SCF did not converge after {it} cycles (residual {errn:.3e})")
        # Full-FP64 fine-grid verification and polish: reuse the exact final cycle when already
        # converged on the fine grid without incremental caches, avoiding a redundant full-FP64 build.
        co_final = c[:, :nocc] * np.sqrt(2.0)
        dm_final = co_final @ co_final.T
        if cached_final is not None:
            veff, e2, self._final_parts, errn_final = cached_final
            f_final = self.h + veff
        else:
            veff, e2, self._final_parts = self._veff_closed(co_final, return_parts=True)
            f_final = self.h + veff
            err_final = f_final @ dm_final @ self.s - self.s @ dm_final @ f_final
            errn_final = float(np.abs(err_final).max())
        if errn_final > self.conv_tol_grad:
            err_final = f_final @ dm_final @ self.s - self.s @ dm_final @ f_final
            p_f, p_e = [f_final], [err_final]
            e_p_old = float(np.einsum("ij,ji->", dm_final, self.h)) + e2 + enuc
            for _ in range(10):
                e, c = self._diag(f_final)
                co_final = c[:, :nocc] * np.sqrt(2.0)
                dm_final = co_final @ co_final.T
                veff, e2, self._final_parts = self._veff_closed(co_final, return_parts=True)
                f_final = self.h + veff
                e_p = float(np.einsum("ij,ji->", dm_final, self.h)) + e2 + enuc
                err_final = f_final @ dm_final @ self.s - self.s @ dm_final @ f_final
                errn_final = float(np.abs(err_final).max())
                self.cycles += 1
                if abs(e_p - e_p_old) < self.conv_tol and errn_final < self.conv_tol_grad:
                    break
                e_p_old = e_p
                p_f.append(f_final)
                p_e.append(err_final)
                if len(p_f) > 8:
                    p_f.pop(0)
                    p_e.pop(0)
                nd = len(p_f)
                b = -np.ones((nd + 1, nd + 1))
                b[nd, nd] = 0.0
                for i in range(nd):
                    for j in range(nd):
                        b[i, j] = float(np.einsum("ij,ij->", p_e[i], p_e[j]))
                rhs = np.zeros(nd + 1)
                rhs[nd] = -1.0
                try:
                    x = np.linalg.solve(b, rhs)[:nd]
                    f_final = sum(xi * fi for xi, fi in zip(x, p_f))
                except np.linalg.LinAlgError:
                    pass
        # Canonicalize occupied and virtual blocks of F[D_final] without changing D_final.
        f_mo_final = c.T @ (self.h + veff) @ c
        eo_can, uo_can = np.linalg.eigh(0.5 * (f_mo_final[:nocc, :nocc] + f_mo_final[:nocc, :nocc].T))
        ev_can, uv_can = np.linalg.eigh(0.5 * (f_mo_final[nocc:, nocc:] + f_mo_final[nocc:, nocc:].T))
        c = np.hstack([c[:, :nocc] @ uo_can, c[:, nocc:] @ uv_can])
        e = np.concatenate([eo_can, ev_can])
        self.e_scf = float(np.einsum("ij,ji->", dm_final, self.h)) + e2 + enuc
        self.mo_energy, self.mo_coeff, self.mo_occ = e, c, occ
        do_stab = (self.stability_check is True) or (
            self.stability_check == "auto" and _has_d_or_f_metal(self.mol) and self.mol.nelectron > 2
        )
        if do_stab:
            self.check_stability(internal=True, external=False, follow=True, max_follow=self.max_stability_follow)
        self.timings["scf"] = time.perf_counter() - t0
        return self.e_scf

    def _semilocal_warm_start_closed(self, nocc: int):
        """Fast coarse-grid Fermi-smeared semilocal PBE warm-start to prevent 3d-TM HF exchange locking."""
        from pyscf import scf
        self._use_grid(self.coarse_grids or self.grids)
        dm_init = scf.hf.init_guess_by_minao(self.mol)
        w0, u0 = np.linalg.eigh(0.5 * (dm_init + dm_init.T))
        k0 = w0 > 1e-12 * max(float(w0.max()), 1e-300)
        co = u0[:, k0] * np.sqrt(w0[k0])
        j = self.fit_j.get_j(dm_init)
        e_xc0, _, vxc = self.fit_j.vxc(None, "pbe", 1.0, 1.0, factors=co, omega=0.0)
        e_init = (float(np.einsum("ij,ji->", dm_init, self.h))
                  + 0.5 * float(np.einsum("ij,ji->", dm_init, j)) + float(e_xc0))
        e, c = self._diag(self.h + j + vxc)
        f_prev = None
        for it in range(18):
            sigma = 0.02 if it < 8 else (0.005 if it < 13 else 0.0)
            occ = _fermi_occ(e, 2 * nocc, sigma, max_occ=2.0)
            keep = occ > 1e-12
            co = c[:, keep] * np.sqrt(occ[keep])
            dm = co @ co.T
            j = self.fit_j.get_j(dm)
            _, _, vxc = self.fit_j.vxc(None, "pbe", 1.0, 1.0, factors=co, omega=0.0)
            f = self.h + j + vxc
            if f_prev is not None:
                f = 0.6 * f + 0.4 * f_prev
            f_prev = f
            e, c = self._diag(f)
        # Variational guard: reject coarse-grid PBE oscillations on ill-conditioned bases (e.g. pcSseg-2 Fe(CO)5).
        co_out = c[:, :nocc] * np.sqrt(2.0)
        dm_out = co_out @ co_out.T
        j_out = self.fit_j.get_j(dm_out)
        e_xc_out, _, _ = self.fit_j.vxc(None, "pbe", 1.0, 1.0, factors=co_out, omega=0.0)
        e_out = (float(np.einsum("ij,ji->", dm_out, self.h))
                 + 0.5 * float(np.einsum("ij,ji->", dm_out, j_out)) + float(e_xc_out))
        if not np.isfinite(e_out) or e_out > e_init:
            return dm_init
        return dm_out

    def _semilocal_warm_start_uks(self, na: int, nb: int):
        """Fast coarse-grid Fermi-smeared semilocal PBE warm-start for open-shell 3d-TM UKS/ROKS."""
        from pyscf import scf
        nao = self.mol.nao
        self._use_grid(self.coarse_grids or self.grids)
        dm_init = scf.uhf.init_guess_by_minao(self.mol)
        dma0, dmb0 = dm_init[0].copy(), dm_init[1].copy()
        # Start from spin-averaged density to establish crystal-field t2g/eg ordering cleanly
        dm_avg = 0.5 * (dma0 + dmb0)
        w0, u0 = np.linalg.eigh(0.5 * (dm_avg + dm_avg.T))
        k0 = w0 > 1e-12 * max(float(w0.max()), 1e-300)
        c0 = u0[:, k0] * np.sqrt(w0[k0])
        j0 = self.fit_j.get_j(2.0 * dm_avg)
        _, _, va0, vb0 = self.fit_j.vxc_uks_rs(None, None, "pbe", 1.0, 1.0, factors_a=c0, factors_b=c0, omega=0.0)
        ea, ca = self._diag(self.h + j0 + 0.5 * (va0 + vb0))
        eb, cb = ea.copy(), ca.copy()
        fa_prev = fb_prev = None
        for it in range(18):
            sigma = 0.02 if it < 8 else (0.005 if it < 13 else 0.0)
            occa = _fermi_occ(ea, na, sigma, max_occ=1.0)
            occb = _fermi_occ(eb, nb, sigma, max_occ=1.0)
            ka = occa > 1e-12
            kb = occb > 1e-12
            coa = ca[:, ka] * np.sqrt(occa[ka]) if np.any(ka) else np.zeros((nao, 0))
            cob = cb[:, kb] * np.sqrt(occb[kb]) if np.any(kb) else np.zeros((nao, 0))
            dma = coa @ coa.T if coa.shape[1] > 0 else np.zeros((nao, nao))
            dmb = cob @ cob.T if cob.shape[1] > 0 else np.zeros((nao, nao))
            j = self.fit_j.get_j(dma + dmb)
            _, _, va, vb = self.fit_j.vxc_uks_rs(None, None, "pbe", 1.0, 1.0, factors_a=coa, factors_b=cob, omega=0.0)
            fa, fb = self.h + j + va, self.h + j + vb
            if fa_prev is not None:
                fa = 0.6 * fa + 0.4 * fa_prev
                fb = 0.6 * fb + 0.4 * fb_prev
            fa_prev, fb_prev = fa, fb
            if self.restricted_open or it < 6:
                f_avg = 0.5 * (fa + fb)
                ea, ca = self._diag(f_avg)
                eb, cb = ea, ca
            else:
                ea, ca = self._diag(fa)
                eb, cb = self._diag(fb)
        # For open-shell d/f-block UKS, lock the target crystal-field orbital occupation via brief
        # coarse-grid Guest-Saunders ROKS pre-conditioning before releasing unconstrained alpha/beta spin.
        if not self.restricted_open and na > nb and self.mol.spin > 0:
            c_ro = ca.copy()
            diis_f, diis_e = [], []
            for _ in range(20):
                coa_r, cob_r = c_ro[:, :na], c_ro[:, :nb]
                dma_r = coa_r @ coa_r.T
                dmb_r = cob_r @ cob_r.T if nb > 0 else np.zeros((nao, nao))
                va_r, vb_r, _ = self._veff_uks(coa_r, cob_r)
                f_eff, grad_r = self._roks_fock_and_grad(self.h + va_r, self.h + vb_r, c_ro, na, nb)
                if grad_r < 5e-3:
                    break
                err_r = f_eff @ (dma_r + dmb_r) @ self.s - self.s @ (dma_r + dmb_r) @ f_eff
                diis_f.append(f_eff)
                diis_e.append(err_r)
                if len(diis_f) > 6:
                    diis_f.pop(0)
                    diis_e.pop(0)
                nd = len(diis_f)
                b_m = -np.ones((nd + 1, nd + 1))
                b_m[nd, nd] = 0.0
                for ii in range(nd):
                    for jj in range(nd):
                        b_m[ii, jj] = float(np.einsum("ij,ij->", diis_e[ii], diis_e[jj]))
                rhs = np.zeros(nd + 1)
                rhs[nd] = -1.0
                try:
                    x = np.linalg.solve(b_m, rhs)[:nd]
                    f_eff = sum(xi * fi for xi, fi in zip(x, diis_f))
                except np.linalg.LinAlgError:
                    pass
                _, c_ro = self._diag(f_eff)
            ca = cb = c_ro
        dma_out = ca[:, :na] @ ca[:, :na].T if na > 0 else np.zeros((nao, nao))
        dmb_out = cb[:, :nb] @ cb[:, :nb].T if nb > 0 else np.zeros((nao, nao))
        return dma_out, dmb_out

    def _make_gpu_pyscf_rks(self, k_single_response: bool = False):
        """Build a lightweight PySCF RHF shell backed by GPU _veff_closed and GPU orbital-Hessian response."""
        from pyscf import scf
        from pyscf.lib import tag_array

        self._use_grid(self.grids)
        self.fit_lr.set_k_single(False)
        self.fit_j.set_k_single(False)
        self._kref, self._kref_pending = None, False
        self._kref_j, self._kref_j_pending = None, False
        self._vref, self._vref_pending = None, False
        tx = self
        nao = self.mol.nao
        resp_k_single = [bool(k_single_response)]

        def dm_to_factors(dm):
            w, u = np.linalg.eigh(0.5 * (dm + dm.T))
            keep = np.abs(w) > 1e-13 * max(float(np.abs(w).max()), 1e-300)
            if not np.any(keep):
                return np.zeros((nao, 0)), np.zeros((nao, 0))
            return u[:, keep] * w[keep], u[:, keep]

        def veff_from_dm(dm):
            tx._use_grid(tx.grids)
            tx.fit_j.set_k_single(False)
            tx.fit_lr.set_k_single(False)
            dm_s = 0.5 * (dm + dm.T)
            co = None
            mo_c = getattr(dm, "mo_coeff", None)
            mo_o = getattr(dm, "mo_occ", None)
            if mo_c is not None and mo_o is not None:
                mo_c = np.asarray(mo_c, dtype=float)
                mo_o = np.asarray(mo_o, dtype=float)
                if mo_c.ndim == 2 and mo_o.ndim == 1 and mo_c.shape == (nao, mo_o.size) and np.all(mo_o >= -1e-12):
                    keep_o = mo_o > 1e-12
                    co_cand = mo_c[:, keep_o] * np.sqrt(mo_o[keep_o]) if np.any(keep_o) else np.zeros((nao, 0))
                    dm_cand = co_cand @ co_cand.T if co_cand.shape[1] > 0 else np.zeros((nao, nao))
                    scale = max(1.0, float(np.abs(dm_s).max()))
                    if np.allclose(dm_cand, dm_s, atol=1e-10 * scale, rtol=0.0):
                        co = co_cand
            if co is None:
                w, u = np.linalg.eigh(dm_s)
                keep = w > 1e-12 * max(float(w.max()), 1e-300)
                co = u[:, keep] * np.sqrt(w[keep]) if np.any(keep) else np.zeros((nao, 0))
            veff, e2, parts = tx._veff_closed(co, return_parts=True)
            return tag_array(veff, ecoul=parts["e_j"], exc=e2 - parts["e_j"], vj=parts["j"])

        def gpu_response(mo_coeff, mo_occ, dm1, hermi=1):
            # Never toggle grids inside gpu_response: every set_grid() allocates permanently from
            # fit_j's bump arena and destroys phi_cache_. check_stability sets coarse_grids once
            # outside Davidson, while Newton SCF keeps fine grids consistent with veff_from_dm.
            dm1 = np.asarray(dm1)
            single_mat = (dm1.ndim == 2)
            dm1s = [dm1] if single_mat else list(dm1)
            co = mo_coeff[:, mo_occ > 0.5] * np.sqrt(2.0)
            max_cols = max(1, co.shape[1])
            dm0 = co @ co.T
            s_co = tx.s @ co
            a_sr_s = tx.a_sr_scf
            w_klr = (tx.a_lr_scf - a_sr_s) if a_sr_s != 0.0 else tx.a_lr_scf
            use_k32 = resp_k_single[0]
            out = []
            # Exploit exact occupied-virtual tangent factorization
            # d1 = u co^T + co u^T (u = 0.5 d1 S co) for 2x-4x fewer K columns and O(eps^2)-cancelling
            # rank-nocc central-FD vxc factors (cp = co + eps*u, cm = co - eps*u).
            for d1 in dm1s:
                d1s = 0.5 * (d1 + d1.T)
                r1 = tx.fit_j.get_j(d1s)
                d1_max = float(np.abs(d1s).max())
                u_tan = 0.5 * (d1s @ s_co) if co.shape[1] > 0 else np.zeros((nao, 0))
                is_tan = (
                    co.shape[1] > 0 and d1_max > 0.0
                    and np.allclose(d1s, co @ u_tan.T + u_tan @ co.T, atol=1e-10 * max(1.0, d1_max), rtol=0.0)
                )
                if use_k32:
                    tx.fit_j.set_k_single(True)
                    tx.fit_lr.set_k_single(True)
                try:
                    if is_tan:
                        if a_sr_s != 0.0:
                            mk = tx._get_k_factors_chunked(tx.fit_j, u_tan, co, max_cols)
                            r1 -= 0.5 * a_sr_s * (mk + mk.T)
                        if w_klr != 0.0:
                            mk = tx._get_k_factors_chunked(tx.fit_lr, u_tan, co, max_cols)
                            r1 -= 0.5 * w_klr * (mk + mk.T)
                    else:
                        x, y = dm_to_factors(d1s)
                        if a_sr_s != 0.0 and x.shape[1] > 0:
                            r1 -= 0.5 * a_sr_s * tx._get_k_factors_chunked(tx.fit_j, x, y, max_cols)
                        if w_klr != 0.0 and x.shape[1] > 0:
                            r1 -= 0.5 * w_klr * tx._get_k_factors_chunked(tx.fit_lr, x, y, max_cols)
                finally:
                    if use_k32:
                        tx.fit_j.set_k_single(False)
                        tx.fit_lr.set_k_single(False)
                nrm = float(np.linalg.norm(d1s))
                if nrm > 1e-15:
                    eps = 1e-6 / nrm
                    if is_tan:
                        cp = co + eps * u_tan
                        cm = co - eps * u_tan
                        _, _, vp = tx.fit_j.vxc(None, tx.sr_kind, 1.0 - a_sr_s, tx.c_sr_scale, factors=cp, omega=tx.omega)
                        _, _, vm = tx.fit_j.vxc(None, tx.sr_kind, 1.0 - a_sr_s, tx.c_sr_scale, factors=cm, omega=tx.omega)
                        r1 += (vp - vm) / (2.0 * eps)
                        if tx.a_lr_scf < 1.0:
                            kind_full = "r2scan" if tx.sr_x in ("r2scan", "r2scan_ityh") else "pbe"
                            _, _, vfp = tx.fit_j.vxc(None, kind_full, 1.0, 0.0, factors=cp, omega=0.0)
                            _, _, vfm = tx.fit_j.vxc(None, kind_full, 1.0, 0.0, factors=cm, omega=0.0)
                            _, _, vsp = tx.fit_j.vxc(None, tx.sr_kind, 1.0, 0.0, factors=cp, omega=tx.omega)
                            _, _, vsm = tx.fit_j.vxc(None, tx.sr_kind, 1.0, 0.0, factors=cm, omega=tx.omega)
                            r1 += (1.0 - tx.a_lr_scf) * ((vfp - vsp) - (vfm - vsm)) / (2.0 * eps)
                    else:
                        _, _, vp = tx.fit_j.vxc(dm0 + eps * d1s, tx.sr_kind, 1.0 - a_sr_s, tx.c_sr_scale, omega=tx.omega)
                        _, _, vm = tx.fit_j.vxc(dm0 - eps * d1s, tx.sr_kind, 1.0 - a_sr_s, tx.c_sr_scale, omega=tx.omega)
                        r1 += (vp - vm) / (2.0 * eps)
                        if tx.a_lr_scf < 1.0:
                            kind_full = "r2scan" if tx.sr_x in ("r2scan", "r2scan_ityh") else "pbe"
                            _, _, vfp = tx.fit_j.vxc(dm0 + eps * d1s, kind_full, 1.0, 0.0, omega=0.0)
                            _, _, vfm = tx.fit_j.vxc(dm0 - eps * d1s, kind_full, 1.0, 0.0, omega=0.0)
                            _, _, vsp = tx.fit_j.vxc(dm0 + eps * d1s, tx.sr_kind, 1.0, 0.0, omega=tx.omega)
                            _, _, vsm = tx.fit_j.vxc(dm0 - eps * d1s, tx.sr_kind, 1.0, 0.0, omega=tx.omega)
                            r1 += (1.0 - tx.a_lr_scf) * ((vfp - vsp) - (vfm - vsm)) / (2.0 * eps)
                out.append(r1)
            return out[0] if single_mat else np.array(out)

        mf = scf.RHF(self.mol)
        mf._resp_k_single = resp_k_single
        mf.verbose = 4 if self.verbose else 0
        mf.conv_tol = self.conv_tol
        mf.conv_tol_grad = self.conv_tol_grad
        mf.max_cycle = self.max_cycle
        mf.get_hcore = lambda mol=None: tx.h
        mf.get_ovlp = lambda mol=None: tx.s
        mf.get_veff = lambda mol=None, dm=None, dm_last=0, vhf_last=0, hermi=1: veff_from_dm(dm)
        mf.energy_elec = lambda dm=None, h1e=None, vhf=None: (
            float(np.einsum("ij,ji->", dm, tx.h)) + float(vhf.ecoul) + float(vhf.exc),
            float(vhf.ecoul) + float(vhf.exc),
        )
        mf.gen_response = lambda mo_coeff=None, mo_occ=None, **kw: (
            lambda dm1: gpu_response(mo_coeff if mo_coeff is not None else mf.mo_coeff,
                                     mo_occ if mo_occ is not None else mf.mo_occ, dm1)
        )
        return mf

    def _configure_newton(self, mf_base, max_cycle: int | None = None):
        """Attach TenXC tolerances, cycle cap, and L_inf/L_2 convergence check to a PySCF CIAH Newton solver."""
        mf_nt = mf_base.newton()
        mf_nt.conv_tol = self.conv_tol
        mf_nt.conv_tol_grad = self.conv_tol_grad
        mf_nt.max_cycle = max(1, int(max_cycle)) if max_cycle is not None else max(30, self.max_cycle // 2)

        def _check_conv(envs):
            de = abs(float(envs["e_tot"]) - float(envs["last_hf_e"]))
            g = envs["g_orb"]
            g_max = float(np.abs(g).max()) if g.size else 0.0
            g_l2 = float(envs["norm_gorb"])
            return (de < self.conv_tol) and (g_l2 < self.conv_tol_grad or g_max < 0.1 * self.conv_tol_grad)

        mf_nt.check_convergence = _check_conv
        return mf_nt

    def _run_scf_closed_newton(self, dm0):
        """Second-order CIAH/SOSCF solver for closed-shell TenXC backed by GPU _veff_closed."""
        mc = self.max_cycle if self.scf_solver == "newton" else None
        mf = self._configure_newton(self._make_gpu_pyscf_rks(), max_cycle=mc)
        mf.kernel(dm0)
        if not mf.converged:
            raise RuntimeError("TenXC RKS second-order Newton SCF did not converge")
        return mf.mo_energy, mf.mo_coeff

    def check_stability(self, internal: bool = True, external: bool = False,
                        follow: bool = True, max_follow: int = 5):
        """Check GPU electronic orbital-Hessian stability and optionally follow negative modes via CIAH Newton.

        Returns (stable: bool, n_follows: int). Updates self.mo_coeff, self.mo_energy, self.e_scf,
        self._final_parts, and self.s2 in-place if instabilities are followed.
        Ref: Seeger & Pople, J. Chem. Phys. 66, 3045 (1977); Bauernschmitt & Ahlrichs, J. Chem. Phys. 104, 9047 (1996).
        """
        from pyscf.scf import stability

        self._use_grid(self.grids)
        self.fit_lr.set_k_single(False)
        self.fit_j.set_k_single(False)
        enuc = self.mol.energy_nuc()
        nao = self.mol.nao
        follows = 0
        stable = True

        if not self.unrestricted:
            nocc = self.mol.nelectron // 2
            use_stab_k32 = (self.single_switch is not None)
            mf = self._make_gpu_pyscf_rks(k_single_response=use_stab_k32)
            mf.mo_coeff = self.mo_coeff
            mf.mo_energy = self.mo_energy
            mf.mo_occ = self.mo_occ
            for _ in range(max(1, max_follow + 1)):
                mf._resp_k_single[0] = use_stab_k32
                if self.coarse_grids is not None:
                    self._use_grid(self.coarse_grids)
                try:
                    mo_new, stable = stability.rhf_internal(
                        mf, with_symmetry=False, verbose=4 if self.verbose else 0,
                        return_status=True, nroots=1, tol=1e-2,
                    )
                finally:
                    mf._resp_k_single[0] = False
                    self._use_grid(self.grids)
                if stable or not follow or follows >= max_follow:
                    break
                follows += 1
                if self.verbose:
                    print(f"TenXC-RKS internal instability #{follows}; following with GPU CIAH Newton", flush=True)
                dm_new = mf.make_rdm1(mo_new, mf.mo_occ)
                mf_nt = self._configure_newton(mf)
                mf_nt.kernel(dm_new)
                if not mf_nt.converged:
                    break
                mf.mo_coeff, mf.mo_energy, mf.mo_occ = mf_nt.mo_coeff, mf_nt.mo_energy, mf_nt.mo_occ
            if follows > 0:
                c = mf.mo_coeff
                co_final = c[:, :nocc] * np.sqrt(2.0)
                dm_final = co_final @ co_final.T
                veff, e2, self._final_parts = self._veff_closed(co_final, return_parts=True)
                f_mo = c.T @ (self.h + veff) @ c
                eo_c, uo_c = np.linalg.eigh(0.5 * (f_mo[:nocc, :nocc] + f_mo[:nocc, :nocc].T))
                ev_c, uv_c = np.linalg.eigh(0.5 * (f_mo[nocc:, nocc:] + f_mo[nocc:, nocc:].T))
                c = np.hstack([c[:, :nocc] @ uo_c, c[:, nocc:] @ uv_c])
                self.mo_coeff = c
                self.mo_energy = np.concatenate([eo_c, ev_c])
                self.e_scf = float(np.einsum("ij,ji->", dm_final, self.h)) + e2 + enuc
        else:
            na, nb = self.mol.nelec
            use_stab_k32 = (self.single_switch is not None)
            mf = self._make_gpu_pyscf_uks(na, nb, k_single_response=use_stab_k32)
            if self.restricted_open:
                mf.mo_coeff = self.mo_coeff[0]
                mf.mo_energy = self.mo_energy[0]
                occ_ro = np.zeros(nao)
                occ_ro[:nb] = 2.0
                occ_ro[nb:na] = 1.0
                mf.mo_occ = occ_ro
            else:
                mf.mo_coeff = np.array([self.mo_coeff[0], self.mo_coeff[1]])
                mf.mo_energy = np.array([self.mo_energy[0], self.mo_energy[1]])
                mf.mo_occ = np.array([self.mo_occ[0], self.mo_occ[1]])
            stab_fn = stability.rohf_internal if self.restricted_open else stability.uhf_internal
            for _ in range(max(1, max_follow + 1)):
                mf._resp_k_single[0] = use_stab_k32
                if self.coarse_grids is not None:
                    self._use_grid(self.coarse_grids)
                try:
                    mo_new, stable = stab_fn(
                        mf, with_symmetry=False, verbose=4 if self.verbose else 0,
                        return_status=True, nroots=1, tol=1e-2,
                    )
                finally:
                    mf._resp_k_single[0] = False
                    self._use_grid(self.grids)
                if stable or not follow or follows >= max_follow:
                    break
                follows += 1
                if self.verbose:
                    tag = "ROKS" if self.restricted_open else "UKS"
                    print(f"TenXC-{tag} internal instability #{follows}; following with GPU CIAH Newton", flush=True)
                dm_new = mf.make_rdm1(mo_new, mf.mo_occ)
                mf_nt = self._configure_newton(mf)
                mf_nt.kernel(dm_new)
                if not mf_nt.converged:
                    break
                mf.mo_coeff, mf.mo_energy, mf.mo_occ = mf_nt.mo_coeff, mf_nt.mo_energy, mf_nt.mo_occ
            if follows > 0:
                if self.restricted_open:
                    ca = mf.mo_coeff.copy()
                    cb = ca
                    ea = mf.mo_energy.copy()
                    eb = ea
                else:
                    ca, cb = mf.mo_coeff[0].copy(), mf.mo_coeff[1].copy()
                    ea, eb = mf.mo_energy[0].copy(), mf.mo_energy[1].copy()
                coa, cob = ca[:, :na], cb[:, :nb]
                dma = coa @ coa.T if na > 0 else np.zeros((nao, nao))
                dmb = cob @ cob.T if nb > 0 else np.zeros((nao, nao))
                va, vb, e2, self._final_parts = self._veff_uks(coa, cob, return_parts=True)
                fa, fb = self.h + va, self.h + vb
                if not self.restricted_open:
                    if na > 0:
                        eo_a, uo_a = np.linalg.eigh(coa.T @ fa @ coa)
                        ca[:, :na] = coa @ uo_a
                        ea[:na] = eo_a
                    if na < nao:
                        cva = ca[:, na:]
                        ev_a, uv_a = np.linalg.eigh(cva.T @ fa @ cva)
                        ca[:, na:] = cva @ uv_a
                        ea[na:] = ev_a
                    if nb > 0:
                        eo_b, uo_b = np.linalg.eigh(cob.T @ fb @ cob)
                        cb[:, :nb] = cob @ uo_b
                        eb[:nb] = eo_b
                    if nb < nao:
                        cvb = cb[:, nb:]
                        ev_b, uv_b = np.linalg.eigh(cvb.T @ fb @ cvb)
                        cb[:, nb:] = cvb @ uv_b
                        eb[nb:] = ev_b
                self.e_scf = float(np.einsum("ij,ji->", dma + dmb, self.h)) + e2 + enuc
                self.mo_coeff = (ca, cb)
                self.mo_energy = (ea, eb)
                if na > 0 and nb > 0:
                    ov = ca[:, :na].T @ self.s @ cb[:, :nb]
                    self.s2 = float(self.s2_ideal + nb - float(np.einsum("ij,ij->", ov, ov)))
                else:
                    self.s2 = self.s2_ideal

        self.scf_stable = bool(stable)
        self.stability_follows = int(follows)
        return self.scf_stable, self.stability_follows

    def _run_scf_one_electron(self):
        """Spin-scaled one-electron CAM SCF, omitting semilocal correlation."""
        a_sr = self.a_sr_scf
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
            k_full = self.fit_j.get_k_factors(ca) if a_sr != 0.0 else None
            xs_sr = 1.0 - a_sr
            # Spin-polarized short-range exchange via exact spin scaling:
            # E_x[rho_a, 0] = 0.5 * E_x[2 rho_a], V_x[rho_a, 0] = V_x[2 rho_a]
            self._use_grid(self.grids)
            e_sr_2, _, v_sr_2 = self.fit_j.vxc(None, self.sr_kind, xs_sr, 0.0, factors=ca * np.sqrt(2.0), omega=self.omega)
            e_sr_x = 0.5 * e_sr_2
            v_sr_x = v_sr_2

            w_klr = self.a_lr_scf - a_sr
            f = self.h + j + v_sr_x - w_klr * k_lr
            if k_full is not None:
                f -= a_sr * k_full
            if self.a_lr_scf < 1.0:
                e_sl, v_sl = self._lr_sl_exchange(ca * np.sqrt(2.0))
                f += (1.0 - self.a_lr_scf) * v_sl
                e_sr_x += 0.5 * (1.0 - self.a_lr_scf) * e_sl
            e_nl, v_nl = 0.0, None
            if self.neural_xc_hook is not None:
                e_nl, v_nl = self.neural_xc_hook(da, self.grids)
                f += v_nl

            e_j = 0.5 * float(np.einsum("ij,ji->", da, j))
            e_k_lr = -0.5 * float(np.einsum("ij,ji->", da, k_lr))
            e_k_full = -0.5 * float(np.einsum("ij,ji->", da, k_full)) if k_full is not None else 0.0
            e_tot = float(np.einsum("ij,ji->", da, self.h)) + e_j + a_sr * e_k_full + w_klr * e_k_lr + e_sr_x + e_nl + enuc
            err = f @ da @ self.s - self.s @ da @ f
            errn = float(np.abs(err).max())
            if e_old is not None and abs(e_tot - e_old) < self.conv_tol and errn < self.conv_tol_grad:
                self.converged = True
                break
            e_old = e_tot
            e, c = self._diag(f)

        self.cycles = it
        if not self.converged:
            raise RuntimeError(f"TenXC SCF did not converge after {it} cycles (residual {errn:.3e})")
        self.e_scf = e_tot
        self.mo_energy = e
        self.mo_coeff = c
        self.mo_occ = np.zeros(self.mol.nao)
        self.mo_occ[0] = 1.0
        self._final_parts = {
            "j": j, "k_lr": k_lr, "k_full": k_full, "e_nl": e_nl, "v_nl": v_nl,
        }
        self.timings["scf"] = time.perf_counter() - t0
        return self.e_scf

    def _lr_sl_exchange_uks(self, co_a, co_b):
        kind = "r2scan" if self.sr_x in ("r2scan", "r2scan_ityh") else "pbe"
        e, _, va, vb = self.fit_j.vxc_uks_rs(None, None, kind, 1.0, 0.0, factors_a=co_a, factors_b=co_b, omega=0.0)
        es, _, vsa, vsb = self.fit_j.vxc_uks_rs(None, None, self.sr_kind, 1.0, 0.0, factors_a=co_a, factors_b=co_b,
                                             omega=self.omega)
        return e - es, va - vsa, vb - vsb

    def _k_uks_pair(self, fit, slot, co_a, co_b, return_parts):
        """Spin-polarized exact exchange (K_a, K_b) with optional polar-aligned incremental FP32 updates."""
        nao = self.mol.nao
        na, nb = co_a.shape[1], co_b.shape[1]
        if return_parts or (not self._kref_uks_pending and self._kref_uks is None):
            ka = self._get_k_factors_chunked(fit, co_a) if na > 0 else np.zeros((nao, nao))
            kb = self._get_k_factors_chunked(fit, co_b) if nb > 0 else np.zeros((nao, nao))
            return ka, kb
        if self._kref_uks is None:
            self._kref_uks = {}
        if slot not in self._kref_uks:
            fit.set_k_single(False)
            ka = self._get_k_factors_chunked(fit, co_a) if na > 0 else np.zeros((nao, nao))
            kb = self._get_k_factors_chunked(fit, co_b) if nb > 0 else np.zeros((nao, nao))
            self._kref_uks[slot] = (co_a.copy(), co_b.copy(), ka, kb)
            return ka, kb
        cra, crb, kra, krb = self._kref_uks[slot]
        if co_a.shape != cra.shape or co_b.shape != crb.shape:
            ka = self._get_k_factors_chunked(fit, co_a) if na > 0 else np.zeros((nao, nao))
            kb = self._get_k_factors_chunked(fit, co_b) if nb > 0 else np.zeros((nao, nao))
            return ka, kb
        fit.set_k_single(True)
        try:
            if na > 0:
                wa, _, vta = np.linalg.svd(co_a.T @ self.s @ cra)
                da = co_a @ (wa @ vta) - cra
                ma = self._get_k_factors_chunked(fit, da, cra)
                ka = kra + ma + ma.T + self._get_k_factors_chunked(fit, da)
            else:
                ka = kra
            if nb > 0:
                wb, _, vtb = np.linalg.svd(co_b.T @ self.s @ crb)
                db = co_b @ (wb @ vtb) - crb
                mb = self._get_k_factors_chunked(fit, db, crb)
                kb = krb + mb + mb.T + self._get_k_factors_chunked(fit, db)
            else:
                kb = krb
        finally:
            fit.set_k_single(False)
        return ka, kb

    def _veff_uks(self, co_a, co_b, return_parts: bool = False, save_ref: bool = False):
        """Effective potentials (va, vb) and 2e+XC energy for unrestricted D_a = co_a co_a^T, D_b = co_b co_b^T."""
        nao = self.mol.nao
        na = co_a.shape[1]
        nb = co_b.shape[1]
        dm_a = co_a @ co_a.T if na > 0 else np.zeros((nao, nao))
        dm_b = co_b @ co_b.T if nb > 0 else np.zeros((nao, nao))
        dm_tot = dm_a + dm_b
        j = self.fit_j.get_j(dm_tot)
        e_j = 0.5 * float(np.einsum("ij,ji->", dm_tot, j))

        a_sr_s = self.a_sr_scf
        xs_sr = 1.0 - a_sr_s
        vref_mode = 0
        fa_arg, fb_arg = co_a, co_b
        if save_ref or (self._vref_uks_pending and not return_parts):
            vref_mode = 1
        elif (self._vref_uks is not None and not return_parts
              and co_a.shape == self._vref_uks[2].shape and co_b.shape == self._vref_uks[3].shape):
            cra, crb = self._vref_uks[2], self._vref_uks[3]
            if na > 0:
                wa, _, vta = np.linalg.svd(co_a.T @ self.s @ cra)
                caa = co_a @ (wa @ vta)
                fa_arg = (caa - cra, caa + cra)
            if nb > 0:
                wb, _, vtb = np.linalg.svd(co_b.T @ self.s @ crb)
                cbb = co_b @ (wb @ vtb)
                fb_arg = (cbb - crb, cbb + crb)
            vref_mode = 3
        self.fit_j.set_xc_mode(vref_mode)
        try:
            e_sr, _, v_sr_a, v_sr_b = self.fit_j.vxc_uks_rs(
                None, None, self.sr_kind, xs_sr, self.c_sr_scale, factors_a=fa_arg, factors_b=fb_arg, omega=self.omega
            )
        finally:
            self.fit_j.set_xc_mode(0)
        if vref_mode == 1:
            self._vref_uks = (v_sr_a.copy(), v_sr_b.copy(), co_a.copy(), co_b.copy())
            self._vref_uks_pending = False
        elif vref_mode == 3:
            v_sr_a = self._vref_uks[0] + v_sr_a
            v_sr_b = self._vref_uks[1] + v_sr_b
        va = j + v_sr_a
        vb = j + v_sr_b
        e_xc = e_sr
        if self.a_lr_scf < 1.0:
            e_sl, v_sla, v_slb = self._lr_sl_exchange_uks(co_a, co_b)
            va += (1.0 - self.a_lr_scf) * v_sla
            vb += (1.0 - self.a_lr_scf) * v_slb
            e_xc += (1.0 - self.a_lr_scf) * e_sl

        k_full_a = k_full_b = None
        e_k_full = 0.0
        if a_sr_s != 0.0:
            k_full_a, k_full_b = self._k_uks_pair(self.fit_j, "j", co_a, co_b, return_parts)
            e_k_full = -0.5 * (float(np.einsum("ij,ji->", dm_a, k_full_a)) +
                               float(np.einsum("ij,ji->", dm_b, k_full_b)))
            va -= a_sr_s * k_full_a
            vb -= a_sr_s * k_full_b

        w_klr_scf = (self.a_lr_scf - a_sr_s) if a_sr_s != 0.0 else self.a_lr_scf
        k_lr_a = k_lr_b = None
        e_k_lr = 0.0
        if w_klr_scf != 0.0 or return_parts:
            k_lr_a, k_lr_b = self._k_uks_pair(self.fit_lr, "lr", co_a, co_b, return_parts)
            e_k_lr = -0.5 * (float(np.einsum("ij,ji->", dm_a, k_lr_a)) +
                             float(np.einsum("ij,ji->", dm_b, k_lr_b)))
            if w_klr_scf != 0.0:
                va -= w_klr_scf * k_lr_a
                vb -= w_klr_scf * k_lr_b
        if self._kref_uks_pending and not return_parts:
            self._kref_uks_pending = False

        e_nl = 0.0
        v_nl_a = v_nl_b = None
        if self.neural_xc_hook is not None:
            e_nl, v_nl = self.neural_xc_hook((dm_a, dm_b), self._on_grid)
            if isinstance(v_nl, tuple):
                v_nl_a, v_nl_b = v_nl
            else:
                v_nl_a = v_nl_b = v_nl
            va += v_nl_a
            vb += v_nl_b

        e_solv, v_solv = 0.0, None
        if self.solvent is not None:
            es, vs = self.solvent.energy_vmat(dm_tot, is_final=return_parts)
            v_solv = np.asarray(vs, dtype=np.float64)
            va += v_solv
            vb += v_solv
            e_solv += float(es)
        if self.embedding is not None:
            ee, ve = self.embedding.energy_vmat(dm_tot, is_final=return_parts)
            ve = np.asarray(ve, dtype=np.float64)
            va += ve
            vb += ve
            v_solv = ve if v_solv is None else (v_solv + ve)
            e_solv += float(ee)

        e2 = e_j + e_xc + a_sr_s * e_k_full + w_klr_scf * e_k_lr + e_nl + e_solv
        if return_parts:
            return va, vb, e2, {
                "j": j, "e_j": e_j, "k_lr_a": k_lr_a, "k_lr_b": k_lr_b, "e_k_lr": e_k_lr,
                "k_full_a": k_full_a, "k_full_b": k_full_b, "e_k_full": e_k_full,
                "e_sr": e_sr, "v_sr_a": v_sr_a, "v_sr_b": v_sr_b,
                "e_nl": e_nl, "v_nl_a": v_nl_a, "v_nl_b": v_nl_b,
                "e_solv": e_solv, "v_solv": v_solv,
            }
        return va, vb, e2

    def _roks_fock_and_grad(self, fa, fb, c, na, nb):
        """Guest-Saunders canonical ROKS effective Fock matrix in AO basis and max MO orbital gradient."""
        mfa = c.T @ fa @ c
        mfb = c.T @ fb @ c
        mfc = 0.5 * (mfa + mfb)
        mo_f = mfc.copy()
        if nb > 0 and na > nb:
            mo_f[:nb, nb:na] = mfb[:nb, nb:na]
            mo_f[nb:na, :nb] = mfb[nb:na, :nb]
        if na > nb and na < self.mol.nao:
            mo_f[nb:na, na:] = mfa[nb:na, na:]
            mo_f[na:, nb:na] = mfa[na:, nb:na]
        grad = 0.0
        if nb > 0 and na > nb:
            grad = max(grad, float(np.abs(mfb[:nb, nb:na]).max()))
        if na > nb and na < self.mol.nao:
            grad = max(grad, float(np.abs(mfa[nb:na, na:]).max()))
        if nb > 0 and na < self.mol.nao:
            grad = max(grad, float(np.abs(mfc[:nb, na:]).max()))
        sc = self.s @ c
        return sc @ mo_f @ sc.T, grad

    def _make_gpu_pyscf_uks(self, na, nb, k_single_response: bool = False):
        """Build a lightweight PySCF UHF/ROHF shell backed by GPU _veff_uks and GPU orbital-Hessian response."""
        from pyscf import scf
        from pyscf.lib import tag_array

        self._use_grid(self.grids)
        self.fit_lr.set_k_single(False)
        self.fit_j.set_k_single(False)
        self._kref_uks, self._kref_uks_pending = None, False
        self._vref_uks, self._vref_uks_pending = None, False
        tx = self
        nao = self.mol.nao
        resp_k_single = [bool(k_single_response)]

        def dm_to_factors(dm):
            w, u = np.linalg.eigh(0.5 * (dm + dm.T))
            keep = np.abs(w) > 1e-13 * max(float(np.abs(w).max()), 1e-300)
            if not np.any(keep):
                return np.zeros((nao, 0)), np.zeros((nao, 0))
            u = u[:, keep]
            w = w[keep]
            return u * w, u

        def veff_from_dm(dm):
            tx._use_grid(tx.grids)
            tx.fit_j.set_k_single(False)
            tx.fit_lr.set_k_single(False)
            dma_s = 0.5 * (dm[0] + dm[0].T)
            dmb_s = 0.5 * (dm[1] + dm[1].T)
            coa = cob = None
            mo_c = getattr(dm, "mo_coeff", None)
            mo_o = getattr(dm, "mo_occ", None)
            if mo_c is not None and mo_o is not None:
                try:
                    mo_ca = mo_cb = mo_oa = mo_ob = None
                    if isinstance(mo_c, np.ndarray) and mo_c.ndim == 2:
                        mo_o_arr = np.asarray(mo_o, dtype=float)
                        if mo_o_arr.ndim == 1 and mo_c.shape == (nao, mo_o_arr.size) and np.all(mo_o_arr >= -1e-12):
                            mo_ca = mo_cb = np.asarray(mo_c, dtype=float)
                            mo_oa = np.clip(mo_o_arr, 0.0, 1.0)
                            mo_ob = np.clip(mo_o_arr - 1.0, 0.0, 1.0)
                    elif len(mo_c) == 2 and len(mo_o) == 2:
                        ca_t = np.asarray(mo_c[0], dtype=float)
                        cb_t = np.asarray(mo_c[1], dtype=float)
                        oa_t = np.asarray(mo_o[0], dtype=float)
                        ob_t = np.asarray(mo_o[1], dtype=float)
                        if (ca_t.ndim == 2 and cb_t.ndim == 2 and oa_t.ndim == 1 and ob_t.ndim == 1
                                and ca_t.shape == (nao, oa_t.size) and cb_t.shape == (nao, ob_t.size)
                                and np.all(oa_t >= -1e-12) and np.all(ob_t >= -1e-12)):
                            mo_ca, mo_cb, mo_oa, mo_ob = ca_t, cb_t, oa_t, ob_t
                    if mo_ca is not None:
                        ka_o = mo_oa > 1e-12
                        kb_o = mo_ob > 1e-12
                        coa_c = mo_ca[:, ka_o] * np.sqrt(mo_oa[ka_o]) if np.any(ka_o) else np.zeros((nao, 0))
                        cob_c = mo_cb[:, kb_o] * np.sqrt(mo_ob[kb_o]) if np.any(kb_o) else np.zeros((nao, 0))
                        da_c = coa_c @ coa_c.T if coa_c.shape[1] > 0 else np.zeros((nao, nao))
                        db_c = cob_c @ cob_c.T if cob_c.shape[1] > 0 else np.zeros((nao, nao))
                        sa = max(1.0, float(np.abs(dma_s).max()))
                        sb = max(1.0, float(np.abs(dmb_s).max()))
                        if (np.allclose(da_c, dma_s, atol=1e-10 * sa, rtol=0.0)
                                and np.allclose(db_c, dmb_s, atol=1e-10 * sb, rtol=0.0)):
                            coa, cob = coa_c, cob_c
                except (TypeError, ValueError):
                    pass
            if coa is None or cob is None:
                wa, ua = np.linalg.eigh(dma_s)
                wb, ub = np.linalg.eigh(dmb_s)
                ka = wa > 1e-12 * max(float(wa.max()), 1e-300)
                kb = wb > 1e-12 * max(float(wb.max()), 1e-300)
                coa = ua[:, ka] * np.sqrt(wa[ka]) if np.any(ka) else np.zeros((nao, 0))
                cob = ub[:, kb] * np.sqrt(wb[kb]) if np.any(kb) else np.zeros((nao, 0))
            va, vb, e2, parts = tx._veff_uks(coa, cob, return_parts=True)
            v = tag_array(np.array([va, vb]), ecoul=parts["e_j"], exc=e2 - parts["e_j"], vj=parts["j"])
            return v

        def gpu_response(mo_coeff, mo_occ, dm1, hermi=1):
            # Never toggle grids inside gpu_response: every set_grid() allocates permanently from
            # fit_j's bump arena and destroys phi_cache_. check_stability sets coarse_grids once
            # outside Davidson, while Newton SCF keeps fine grids consistent with veff_from_dm.
            dm1 = np.asarray(dm1)
            single_mat = (dm1.ndim == 3)
            dm1s = [dm1] if single_mat else list(dm1)
            if isinstance(mo_coeff, np.ndarray) and mo_coeff.ndim == 2:
                ca_o = mo_coeff[:, mo_occ > 0.5]
                cb_o = mo_coeff[:, mo_occ > 1.5]
            else:
                ca_o = mo_coeff[0][:, mo_occ[0] > 0.5]
                cb_o = mo_coeff[1][:, mo_occ[1] > 0.5]
            max_cols = max(1, ca_o.shape[1], cb_o.shape[1])
            dm0_a = ca_o @ ca_o.T
            dm0_b = cb_o @ cb_o.T
            s_ca = tx.s @ ca_o
            s_cb = tx.s @ cb_o
            a_sr_s = tx.a_sr_scf
            w_klr = (tx.a_lr_scf - a_sr_s) if a_sr_s != 0.0 else tx.a_lr_scf
            use_k32 = resp_k_single[0]
            out = []
            # Exploit exact occupied-virtual tangent factorization
            # d1_s = u_s c_s^T + c_s u_s^T (u_s = d1_s S c_s) for faster K
            # and O(eps^2)-cancelling rank-n_s central-FD vxc_uks factors.
            for d1 in dm1s:
                d1a, d1b = 0.5 * (d1[0] + d1[0].T), 0.5 * (d1[1] + d1[1].T)
                vj1 = tx.fit_j.get_j(d1a + d1b)
                r1a = vj1.copy()
                r1b = vj1.copy()
                da_max = float(np.abs(d1a).max())
                db_max = float(np.abs(d1b).max())
                ua_tan = d1a @ s_ca if ca_o.shape[1] > 0 else np.zeros((nao, 0))
                ub_tan = d1b @ s_cb if cb_o.shape[1] > 0 else np.zeros((nao, 0))
                ta_ok = (
                    (ca_o.shape[1] == 0 and da_max <= 1e-12)
                    or (ca_o.shape[1] > 0 and np.allclose(d1a, ca_o @ ua_tan.T + ua_tan @ ca_o.T,
                                                          atol=1e-10 * max(1.0, da_max), rtol=0.0))
                )
                tb_ok = (
                    (cb_o.shape[1] == 0 and db_max <= 1e-12)
                    or (cb_o.shape[1] > 0 and np.allclose(d1b, cb_o @ ub_tan.T + ub_tan @ cb_o.T,
                                                          atol=1e-10 * max(1.0, db_max), rtol=0.0))
                )
                if use_k32:
                    tx.fit_j.set_k_single(True)
                    tx.fit_lr.set_k_single(True)
                try:
                    if ta_ok:
                        if ca_o.shape[1] > 0 and da_max > 1e-15:
                            if a_sr_s != 0.0:
                                mk = tx._get_k_factors_chunked(tx.fit_j, ua_tan, ca_o, max_cols)
                                r1a -= a_sr_s * (mk + mk.T)
                            if w_klr != 0.0:
                                mk = tx._get_k_factors_chunked(tx.fit_lr, ua_tan, ca_o, max_cols)
                                r1a -= w_klr * (mk + mk.T)
                    else:
                        xa, ya = dm_to_factors(d1a)
                        if a_sr_s != 0.0 and xa.shape[1] > 0:
                            r1a -= a_sr_s * tx._get_k_factors_chunked(tx.fit_j, xa, ya, max_cols)
                        if w_klr != 0.0 and xa.shape[1] > 0:
                            r1a -= w_klr * tx._get_k_factors_chunked(tx.fit_lr, xa, ya, max_cols)
                    if tb_ok:
                        if cb_o.shape[1] > 0 and db_max > 1e-15:
                            if a_sr_s != 0.0:
                                mk = tx._get_k_factors_chunked(tx.fit_j, ub_tan, cb_o, max_cols)
                                r1b -= a_sr_s * (mk + mk.T)
                            if w_klr != 0.0:
                                mk = tx._get_k_factors_chunked(tx.fit_lr, ub_tan, cb_o, max_cols)
                                r1b -= w_klr * (mk + mk.T)
                    else:
                        xb, yb = dm_to_factors(d1b)
                        if a_sr_s != 0.0 and xb.shape[1] > 0:
                            r1b -= a_sr_s * tx._get_k_factors_chunked(tx.fit_j, xb, yb, max_cols)
                        if w_klr != 0.0 and xb.shape[1] > 0:
                            r1b -= w_klr * tx._get_k_factors_chunked(tx.fit_lr, xb, yb, max_cols)
                finally:
                    if use_k32:
                        tx.fit_j.set_k_single(False)
                        tx.fit_lr.set_k_single(False)
                # Central finite difference on GPU vxc_uks_rs along tangent (d1a, d1b)
                nrm = max(float(np.linalg.norm(d1a)), float(np.linalg.norm(d1b)))
                if nrm > 1e-15:
                    eps = 1e-6 / nrm
                    if ta_ok and tb_ok:
                        cpa = ca_o + eps * ua_tan
                        cma = ca_o - eps * ua_tan
                        cpb = cb_o + eps * ub_tan
                        cmb = cb_o - eps * ub_tan
                        _, _, vap, vbp = tx.fit_j.vxc_uks_rs(None, None, tx.sr_kind, 1.0 - a_sr_s, tx.c_sr_scale,
                                                             factors_a=cpa, factors_b=cpb, omega=tx.omega)
                        _, _, vam, vbm = tx.fit_j.vxc_uks_rs(None, None, tx.sr_kind, 1.0 - a_sr_s, tx.c_sr_scale,
                                                             factors_a=cma, factors_b=cmb, omega=tx.omega)
                        r1a += (vap - vam) / (2.0 * eps)
                        r1b += (vbp - vbm) / (2.0 * eps)
                        if tx.a_lr_scf < 1.0:
                            kind_full = "r2scan" if tx.sr_x in ("r2scan", "r2scan_ityh") else "pbe"
                            _, _, vfap, vfbp = tx.fit_j.vxc_uks_rs(None, None, kind_full, 1.0, 0.0,
                                                                   factors_a=cpa, factors_b=cpb, omega=0.0)
                            _, _, vfam, vfbm = tx.fit_j.vxc_uks_rs(None, None, kind_full, 1.0, 0.0,
                                                                   factors_a=cma, factors_b=cmb, omega=0.0)
                            _, _, vsap, vsbp = tx.fit_j.vxc_uks_rs(None, None, tx.sr_kind, 1.0, 0.0,
                                                                   factors_a=cpa, factors_b=cpb, omega=tx.omega)
                            _, _, vsam, vsbm = tx.fit_j.vxc_uks_rs(None, None, tx.sr_kind, 1.0, 0.0,
                                                                   factors_a=cma, factors_b=cmb, omega=tx.omega)
                            r1a += (1.0 - tx.a_lr_scf) * ((vfap - vsap) - (vfam - vsam)) / (2.0 * eps)
                            r1b += (1.0 - tx.a_lr_scf) * ((vfbp - vsbp) - (vfbm - vsbm)) / (2.0 * eps)
                    else:
                        _, _, vap, vbp = tx.fit_j.vxc_uks_rs(dm0_a + eps * d1a, dm0_b + eps * d1b, tx.sr_kind,
                                                             1.0 - a_sr_s, tx.c_sr_scale, omega=tx.omega)
                        _, _, vam, vbm = tx.fit_j.vxc_uks_rs(dm0_a - eps * d1a, dm0_b - eps * d1b, tx.sr_kind,
                                                             1.0 - a_sr_s, tx.c_sr_scale, omega=tx.omega)
                        r1a += (vap - vam) / (2.0 * eps)
                        r1b += (vbp - vbm) / (2.0 * eps)
                        if tx.a_lr_scf < 1.0:
                            kind_full = "r2scan" if tx.sr_x in ("r2scan", "r2scan_ityh") else "pbe"
                            _, _, vfap, vfbp = tx.fit_j.vxc_uks_rs(dm0_a + eps * d1a, dm0_b + eps * d1b, kind_full,
                                                                   1.0, 0.0, omega=0.0)
                            _, _, vfam, vfbm = tx.fit_j.vxc_uks_rs(dm0_a - eps * d1a, dm0_b - eps * d1b, kind_full,
                                                                   1.0, 0.0, omega=0.0)
                            _, _, vsap, vsbp = tx.fit_j.vxc_uks_rs(dm0_a + eps * d1a, dm0_b + eps * d1b, tx.sr_kind,
                                                                   1.0, 0.0, omega=tx.omega)
                            _, _, vsam, vsbm = tx.fit_j.vxc_uks_rs(dm0_a - eps * d1a, dm0_b - eps * d1b, tx.sr_kind,
                                                                   1.0, 0.0, omega=tx.omega)
                            r1a += (1.0 - tx.a_lr_scf) * ((vfap - vsap) - (vfam - vsam)) / (2.0 * eps)
                            r1b += (1.0 - tx.a_lr_scf) * ((vfbp - vsbp) - (vfbm - vsbm)) / (2.0 * eps)
                out.append(np.array([r1a, r1b]))
            return out[0] if single_mat else np.array(out)

        base_cls = scf.rohf.ROHF if self.restricted_open else scf.uhf.UHF
        mf = base_cls(self.mol)
        mf._resp_k_single = resp_k_single
        mf.verbose = 4 if self.verbose else 0
        mf.conv_tol = self.conv_tol
        mf.conv_tol_grad = self.conv_tol_grad
        mf.max_cycle = self.max_cycle
        mf.get_hcore = lambda mol=None: tx.h
        mf.get_ovlp = lambda mol=None: tx.s
        mf.get_veff = lambda mol=None, dm=None, dm_last=0, vhf_last=0, hermi=1: veff_from_dm(dm)
        mf.energy_elec = lambda dm=None, h1e=None, vhf=None: (
            float(np.einsum("ij,ji->", dm[0] + dm[1], tx.h)) + float(vhf.ecoul) + float(vhf.exc),
            float(vhf.ecoul) + float(vhf.exc),
        )
        mf.gen_response = lambda mo_coeff=None, mo_occ=None, **kw: (
            lambda dm1: gpu_response(mo_coeff if mo_coeff is not None else mf.mo_coeff,
                                     mo_occ if mo_occ is not None else mf.mo_occ, dm1)
        )
        return mf

    def _run_scf_uks_newton(self, dm0_pair, na, nb):
        """Second-order CIAH/SOSCF solver via PySCF scf.newton backed by GPU _veff_uks (Fe/Ni/Cu SCF rebels)."""
        mc = self.max_cycle if self.scf_solver == "newton" else None
        mf = self._configure_newton(self._make_gpu_pyscf_uks(na, nb), max_cycle=mc)
        mf.kernel(dm0_pair)
        if not mf.converged:
            raise RuntimeError("TenXC UKS/ROKS second-order Newton SCF did not converge")
        if self.restricted_open:
            c = mf.mo_coeff
            return (c, c), (mf.mo_energy, mf.mo_energy)
        return (mf.mo_coeff[0], mf.mo_coeff[1]), (mf.mo_energy[0], mf.mo_energy[1])

    def _run_scf_uks(self, dm0=None):
        """Unrestricted (UKS) or Restricted Open-Shell (ROKS) Tier-1 SCF with adaptive level-shift + SOSCF fallback."""
        from pyscf import scf

        t0 = time.perf_counter()
        na, nb = self.mol.nelec
        nao = self.mol.nao
        enuc = self.mol.energy_nuc()
        self.fit_lr.set_k_single(False)
        self.fit_j.set_k_single(False)
        self._kref_uks, self._kref_uks_pending = None, False
        self._vref_uks, self._vref_uks_pending = None, False

        if dm0 is None:
            if self.warm_start == "semilocal" or (self.warm_start == "auto" and _has_d_or_f_metal(self.mol)):
                use_ws_single = self.single_switch is not None
                self.fit_lr.set_k_single(use_ws_single)
                self.fit_j.set_k_single(use_ws_single)
                try:
                    dma0, dmb0 = self._semilocal_warm_start_uks(na, nb)
                finally:
                    self.fit_lr.set_k_single(False)
                    self.fit_j.set_k_single(False)
            else:
                dm_init = scf.uhf.init_guess_by_minao(self.mol)
                dma0, dmb0 = dm_init[0].copy(), dm_init[1].copy()
            # If user explicitly asked for broken-symmetry UKS on a singlet (spin==0), break spin symmetry cleanly.
            if self.mol.spin == 0 and not self.restricted_open and np.allclose(dma0, dmb0, atol=1e-8):
                # Mix HOMO/LUMO on alpha vs beta from core+minao Fock
                self._use_grid(self.coarse_grids or self.grids)
                w0, u0 = np.linalg.eigh(0.5 * (dma0 + dma0.T))
                k0 = w0 > 1e-12 * max(float(w0.max()), 1e-300)
                c0 = u0[:, k0] * np.sqrt(w0[k0])
                va0, _, _ = self._veff_uks(c0, c0)
                _, cg = self._diag(self.h + va0)
                if na > 0 and na < nao:
                    ca_g, cb_g = cg.copy(), cg.copy()
                    h_orb, l_orb = cg[:, na - 1].copy(), cg[:, na].copy()
                    ca_g[:, na - 1] = (h_orb + l_orb) / np.sqrt(2.0)
                    cb_g[:, na - 1] = (h_orb - l_orb) / np.sqrt(2.0)
                    dma0 = ca_g[:, :na] @ ca_g[:, :na].T
                    dmb0 = cb_g[:, :nb] @ cb_g[:, :nb].T
        else:
            dma0, dmb0 = np.asarray(dm0[0], float), np.asarray(dm0[1], float)

        cached_final = None
        if self.scf_solver == "newton":
            (ca, cb), (ea, eb) = self._run_scf_uks_newton(np.array([dma0, dmb0]), na, nb)
            self.converged = True
            self.cycles = 1
        else:
            self._use_grid(self.coarse_grids or self.grids)
            single = self.single_switch is not None
            uks_single_switch = min(self.single_switch, 1.0e-4) if single else 0.0
            self.fit_lr.set_k_single(single)
            self.fit_j.set_k_single(single)
            fp32_fine_iters = 0
            prev_fp32_errn = np.inf
            inc_iters = 0
            prev_inc_errn = np.inf
            diis_shifted = 0
            prev_fp64_errn = np.inf

            def _uks_1cycle_converged(fa_m, fb_m, ca_m, cb_m, errn_val):
                if self.single_switch is None or self.conv_tol < 1e-9:
                    return False
                grad_lim = min(self.conv_tol_grad, 1.5e-5)
                if self.restricted_open or errn_val >= grad_lim:
                    return False
                fov_lim = min(self.conv_tol_grad, 1.0e-5)
                de_b = 0.0
                for fm, cm, no_s in ((fa_m, ca_m, na), (fb_m, cb_m, nb)):
                    if no_s <= 0 or no_s >= nao:
                        continue
                    co_u, cv_u = cm[:, :no_s], cm[:, no_s:]
                    f_oo = co_u.T @ fm @ co_u
                    f_vv = cv_u.T @ fm @ cv_u
                    eo_u, uo = np.linalg.eigh(0.5 * (f_oo + f_oo.T))
                    ev_u, uv = np.linalg.eigh(0.5 * (f_vv + f_vv.T))
                    f_ov = uv.T @ (cv_u.T @ fm @ co_u) @ uo
                    if float(np.abs(f_ov).max()) >= fov_lim:
                        return False
                    gap = np.maximum(ev_u[:, None] - eo_u[None, :], 0.05)
                    de_b += float(np.sum((f_ov * f_ov) / gap))
                return de_b < self.conv_tol

            try:
                wa0, ua0 = np.linalg.eigh(0.5 * (dma0 + dma0.T))
                wb0, ub0 = np.linalg.eigh(0.5 * (dmb0 + dmb0.T))
                ka0 = wa0 > 1e-12 * max(float(wa0.max()), 1e-300)
                kb0 = wb0 > 1e-12 * max(float(wb0.max()), 1e-300)
                coa0 = ua0[:, ka0] * np.sqrt(wa0[ka0]) if np.any(ka0) else np.zeros((nao, 0))
                cob0 = ub0[:, kb0] * np.sqrt(wb0[kb0]) if np.any(kb0) else np.zeros((nao, 0))
                va0, vb0, _ = self._veff_uks(coa0, cob0)
                if self.restricted_open:
                    ea, ca = self._diag(self.h + 0.5 * (va0 + vb0))
                    eb, cb = ea, ca
                else:
                    ea, ca = self._diag(self.h + va0)
                    eb, cb = self._diag(self.h + vb0)

                diis_f, diis_e = [], []
                e_old = None
                shift = self.level_shift
                osc_count = 0
                self.converged = False
                for it in range(1, self.max_cycle + 1):
                    coa = ca[:, :na]
                    cob = cb[:, :nb]
                    dma = coa @ coa.T if na > 0 else np.zeros((nao, nao))
                    dmb = cob @ cob.T if nb > 0 else np.zeros((nao, nao))
                    in_inc = (self._vref_uks is not None or self._kref_uks is not None)
                    exact_now = (not single and self._on_grid is self.grids and not in_inc
                                 and not self._vref_uks_pending and not self._kref_uks_pending)
                    want_parts = exact_now and ((self.a_lr_scf - self.a_sr_scf) != 0.0 or self.a_sr_scf == 0.0)
                    if want_parts:
                        va, vb, e2, parts_now = self._veff_uks(coa, cob, return_parts=True)
                    else:
                        va, vb, e2 = self._veff_uks(coa, cob)
                        parts_now = None
                    fa = self.h + va
                    fb = self.h + vb
                    e_tot = float(np.einsum("ij,ji->", dma + dmb, self.h)) + e2 + enuc
                    if self.restricted_open:
                        f_eff, errn = self._roks_fock_and_grad(fa, fb, ca, na, nb)
                        err_vec = f_eff @ (dma + dmb) @ self.s - self.s @ (dma + dmb) @ f_eff
                    else:
                        erra = fa @ dma @ self.s - self.s @ dma @ fa
                        errb = fb @ dmb @ self.s - self.s @ dmb @ fb
                        errn = max(float(np.abs(erra).max()), float(np.abs(errb).max()))
                        err_vec = (erra, errb)
                    if self.verbose:
                        print(f"TenXC-UKS {it:3d} E={e_tot:.10f} grad={errn:.2e} shift={shift:.2f}", flush=True)

                    if single and self._on_grid is self.grids:
                        fp32_fine_iters += 1
                    to_grid = (self._on_grid is not self.grids) and (errn < self.coarse_switch)
                    fp32_stalled = (fp32_fine_iters >= 6 and errn < 2.0e-4 and errn > 0.92 * prev_fp32_errn)
                    to_double = single and (self._on_grid is self.grids) and (
                        errn < uks_single_switch or fp32_stalled or (fp32_fine_iters >= 28 and errn < 1.0e-3)
                    )
                    if single and self._on_grid is self.grids:
                        prev_fp32_errn = min(prev_fp32_errn, errn)
                    if (not single) and (self._on_grid is self.grids) and in_inc:
                        inc_iters += 1
                    exact_thr = min(self.conv_tol_grad, 5.0e-6) if self.conv_tol_grad <= 1.0e-4 else self.conv_tol_grad
                    inc_stalled = (inc_iters >= 4) or (inc_iters >= 2 and errn > 0.90 * prev_inc_errn)
                    to_exact = (not single) and (self._on_grid is self.grids) and in_inc and (errn < exact_thr or inc_stalled)
                    if (not single) and (self._on_grid is self.grids) and in_inc:
                        prev_inc_errn = min(prev_inc_errn, errn)
                    if to_grid or to_double or to_exact:
                        can_shift_diis = (
                            (not to_grid) and (to_double or to_exact) and len(diis_f) > 0 and errn <= 2.0e-4
                        )
                        if can_shift_diis:
                            f_32 = f_eff if self.restricted_open else (fa, fb)
                            err_32 = err_vec
                            old_diis_f = diis_f[-4:]
                            old_diis_e = diis_e[-4:]
                        errn_before = errn
                        if to_grid:
                            self._use_grid(self.grids)
                        entering_double = to_double or (single and self._on_grid is self.grids and errn < uks_single_switch)
                        if entering_double:
                            single = False
                            self.fit_lr.set_k_single(False)
                            self.fit_j.set_k_single(False)
                            self._vref_uks, self._vref_uks_pending = None, False
                            self._kref_uks, self._kref_uks_pending = None, False
                        if to_exact:
                            self._vref_uks, self._vref_uks_pending = None, False
                            self._kref_uks, self._kref_uks_pending = None, False
                            self.fit_lr.set_k_single(False)
                            self.fit_j.set_k_single(False)
                            inc_iters = 0
                            prev_inc_errn = np.inf
                        diis_f, diis_e = [], []
                        diis_shifted = 0
                        prev_fp64_errn = np.inf
                        exact_transition = (not single) and (self._on_grid is self.grids) and (entering_double or to_exact)
                        want_parts_t = exact_transition and ((self.a_lr_scf - self.a_sr_scf) != 0.0 or self.a_sr_scf == 0.0)
                        arm_inc = entering_double and (not to_grid) and (errn_before > 8.0e-6)
                        if want_parts_t:
                            va, vb, e2, parts_t = self._veff_uks(coa, cob, return_parts=True, save_ref=arm_inc)
                        else:
                            va, vb, e2 = self._veff_uks(coa, cob, save_ref=arm_inc)
                            parts_t = None
                        fa, fb = self.h + va, self.h + vb
                        e_tot = float(np.einsum("ij,ji->", dma + dmb, self.h)) + e2 + enuc
                        if self.restricted_open:
                            f_eff, errn = self._roks_fock_and_grad(fa, fb, ca, na, nb)
                            err_vec = f_eff @ (dma + dmb) @ self.s - self.s @ (dma + dmb) @ f_eff
                        else:
                            erra = fa @ dma @ self.s - self.s @ dma @ fa
                            errb = fb @ dmb @ self.s - self.s @ dmb @ fb
                            errn = max(float(np.abs(erra).max()), float(np.abs(errb).max()))
                            err_vec = (erra, errb)
                        if exact_transition and _uks_1cycle_converged(fa, fb, ca, cb, errn):
                            self._vref_uks = self._kref_uks = None
                            self.converged = True
                            if parts_t is not None:
                                cached_final = (va, vb, e2, parts_t)
                            break
                        if arm_inc and errn > 8.0e-6 and parts_t is not None:
                            kref_u = {}
                            if self.a_sr_scf != 0.0 and parts_t["k_full_a"] is not None:
                                kref_u["j"] = (coa.copy(), cob.copy(), parts_t["k_full_a"], parts_t["k_full_b"])
                            w_klr_scf = (self.a_lr_scf - self.a_sr_scf) if self.a_sr_scf != 0.0 else self.a_lr_scf
                            if w_klr_scf != 0.0 and parts_t["k_lr_a"] is not None:
                                kref_u["lr"] = (coa.copy(), cob.copy(), parts_t["k_lr_a"], parts_t["k_lr_b"])
                            self._kref_uks = kref_u if kref_u else None
                            inc_iters = 0
                            prev_inc_errn = errn
                        else:
                            self._vref_uks = self._kref_uks = None
                        if can_shift_diis and not self._vref_uks_pending and not self._kref_uks_pending:
                            if self.restricted_open:
                                df = f_eff - f_32
                                d_err = err_vec - err_32
                                diis_f = [fi + df for fi in old_diis_f]
                                diis_e = [ei + d_err for ei in old_diis_e]
                            else:
                                dfa, dfb = fa - f_32[0], fb - f_32[1]
                                dea, deb = erra - err_32[0], errb - err_32[1]
                                diis_f = [(fi[0] + dfa, fi[1] + dfb) for fi in old_diis_f]
                                diis_e = [(ei[0] + dea, ei[1] + deb) for ei in old_diis_e]
                            diis_shifted = len(diis_f)
                            prev_fp64_errn = errn
                        e_old = None
                    elif exact_now and (
                        (e_old is not None and abs(e_tot - e_old) < self.conv_tol and errn < self.conv_tol_grad)
                        or _uks_1cycle_converged(fa, fb, ca, cb, errn)
                    ):
                        self.converged = True
                        if parts_now is not None:
                            cached_final = (va, vb, e2, parts_now)
                        break

                    if diis_shifted > 0 and exact_now:
                        n_pure = len(diis_f) - diis_shifted
                        if n_pure >= 3 or (n_pure >= 1 and errn > 0.95 * prev_fp64_errn):
                            diis_f = diis_f[diis_shifted:]
                            diis_e = diis_e[diis_shifted:]
                            diis_shifted = 0
                        else:
                            prev_fp64_errn = min(prev_fp64_errn, errn)

                    # Adaptive level-shift backoff if energy rises repeatedly on open-shell 3d-TM systems
                    if e_old is not None and e_tot > e_old + 1e-4 and errn > 1e-3:
                        osc_count += 1
                        if osc_count >= 3 and shift < 0.5:
                            shift = max(0.2, shift + 0.15)
                            diis_f, diis_e = [], []
                            diis_shifted = 0
                            osc_count = 0
                    elif errn < 1e-3 and shift > self.level_shift:
                        shift = self.level_shift
                    e_old = e_tot

                    diis_f.append(f_eff if self.restricted_open else (fa, fb))
                    diis_e.append(err_vec)
                    if len(diis_f) > 8:
                        diis_f.pop(0)
                        diis_e.pop(0)
                        if diis_shifted > 0:
                            diis_shifted -= 1
                    nd = len(diis_f)
                    b = -np.ones((nd + 1, nd + 1))
                    b[nd, nd] = 0.0
                    for i in range(nd):
                        for j in range(nd):
                            if self.restricted_open:
                                b[i, j] = float(np.einsum("ij,ij->", diis_e[i], diis_e[j]))
                            else:
                                b[i, j] = (float(np.einsum("ij,ij->", diis_e[i][0], diis_e[j][0])) +
                                           float(np.einsum("ij,ij->", diis_e[i][1], diis_e[j][1])))
                    rhs = np.zeros(nd + 1)
                    rhs[nd] = -1.0
                    try:
                        x = np.linalg.solve(b, rhs)[:nd]
                        if self.restricted_open:
                            f_eff = sum(xi * fi for xi, fi in zip(x, diis_f))
                        else:
                            fa = sum(xi * fi[0] for xi, fi in zip(x, diis_f))
                            fb = sum(xi * fi[1] for xi, fi in zip(x, diis_f))
                    except np.linalg.LinAlgError:
                        pass

                    if self.restricted_open:
                        if shift > 0.0:
                            f_eff = f_eff + shift * (self.s - self.s @ (dma + dmb) * 0.5 @ self.s)
                        ea, ca = self._diag(f_eff)
                        eb, cb = ea, ca
                    else:
                        if shift > 0.0:
                            fa = fa + shift * (self.s - self.s @ dma @ self.s)
                            fb = fb + shift * (self.s - self.s @ dmb @ self.s)
                        ea, ca = self._diag(fa)
                        eb, cb = self._diag(fb)
            finally:
                self.fit_lr.set_k_single(False)
                self.fit_j.set_k_single(False)
                self._kref_uks, self._kref_uks_pending = None, False
                self._vref_uks, self._vref_uks_pending = None, False

            self.cycles = it
            if not self.converged:
                if self.scf_solver == "auto" and self.max_cycle > 1:
                    from pyscf.lib import tag_array
                    if self.verbose:
                        print("TenXC-UKS DIIS did not converge; escalating to GPU CIAH second-order Newton SCF",
                              flush=True)
                    if self.restricted_open:
                        occ_ro = np.zeros(nao)
                        occ_ro[:nb] = 2.0
                        occ_ro[nb:na] = 1.0
                        dm_esc = tag_array(np.array([dma, dmb]), mo_coeff=ca, mo_occ=occ_ro)
                    else:
                        oa_esc = np.zeros(nao)
                        ob_esc = np.zeros(nao)
                        oa_esc[:na] = 1.0
                        ob_esc[:nb] = 1.0
                        dm_esc = tag_array(np.array([dma, dmb]), mo_coeff=np.array([ca, cb]),
                                           mo_occ=np.array([oa_esc, ob_esc]))
                    (ca, cb), (ea, eb) = self._run_scf_uks_newton(dm_esc, na, nb)
                    self.converged = True
                else:
                    raise RuntimeError(f"TenXC UKS SCF did not converge after {it} cycles (residual {errn:.3e})")

        # Final fine-grid canonicalization and exact <S^2>
        self._use_grid(self.grids)
        coa = ca[:, :na]
        cob = cb[:, :nb]
        dma = coa @ coa.T if na > 0 else np.zeros((nao, nao))
        dmb = cob @ cob.T if nb > 0 else np.zeros((nao, nao))
        if cached_final is not None:
            va, vb, e2, self._final_parts = cached_final
        else:
            va, vb, e2, self._final_parts = self._veff_uks(coa, cob, return_parts=True)
        fa, fb = self.h + va, self.h + vb
        if not self.restricted_open:
            # Canonicalize occupied and virtual blocks separately so mo_energy is exact F[D_final] eigenvalues
            if na > 0:
                eo_a, uo_a = np.linalg.eigh(coa.T @ fa @ coa)
                ca[:, :na] = coa @ uo_a
                ea[:na] = eo_a
            if na < nao:
                cva = ca[:, na:]
                ev_a, uv_a = np.linalg.eigh(cva.T @ fa @ cva)
                ca[:, na:] = cva @ uv_a
                ea[na:] = ev_a
            if nb > 0:
                eo_b, uo_b = np.linalg.eigh(cob.T @ fb @ cob)
                cb[:, :nb] = cob @ uo_b
                eb[:nb] = eo_b
            if nb < nao:
                cvb = cb[:, nb:]
                ev_b, uv_b = np.linalg.eigh(cvb.T @ fb @ cvb)
                cb[:, nb:] = cvb @ uv_b
                eb[nb:] = ev_b
        self.e_scf = float(np.einsum("ij,ji->", dma + dmb, self.h)) + e2 + enuc
        occa = np.zeros(nao)
        occb = np.zeros(nao)
        occa[:na] = 1.0
        occb[:nb] = 1.0
        self.mo_coeff = (ca, cb)
        self.mo_energy = (ea, eb)
        self.mo_occ = (occa, occb)
        sz = 0.5 * (na - nb)
        self.s2_ideal = float(sz * (sz + 1.0))
        if na > 0 and nb > 0:
            ov = ca[:, :na].T @ self.s @ cb[:, :nb]
            self.s2 = float(self.s2_ideal + nb - float(np.einsum("ij,ij->", ov, ov)))
        else:
            self.s2 = self.s2_ideal
        do_stab = (self.stability_check is True) or (
            self.stability_check == "auto" and _has_d_or_f_metal(self.mol) and self.mol.nelectron > 2
        )
        if do_stab:
            self.check_stability(internal=True, external=False, follow=True, max_follow=self.max_stability_follow)
        self.timings["scf"] = time.perf_counter() - t0
        return self.e_scf

    def kernel(self, dm0=None) -> float:
        """Run full TenXC v3 calculation (Tier-1 SCF + Tier-2 post-SCF lr-HF, lr-rSE, lr-dRPA [+ lr-SOSEX/AXK])."""
        self.response_layout.clear()
        if not self._screened and self.response_gpus is None:
            return self._kernel(dm0)
        complete = False
        try:
            if self._screened and (self.mol.spin != 0 or self.mol.nelectron < 2 or self.sr_kind != "sr_r2scan_drpa"
                                  or any(getattr(self, k) != v for k, v in self._SCREENED.items())):
                raise ValueError("incompatible settings for the fixed TenXC.screened closed-shell preset")
            if self.response_gpus is not None:
                # Reject invisible ordinals before building any fits or running the SCF.
                import ctypes
                from ._lib import check, lib

                free, total = ctypes.c_double(), ctypes.c_double()
                for gpu in dict.fromkeys(self.response_gpus):
                    check(lib().ldft_gpu_mem_info_on(gpu, ctypes.byref(free), ctypes.byref(total)))
            if hasattr(self, "fit_j"):
                self.timings.clear()
                self._use_grid(self.coarse_grids or self.grids)
            result = self._kernel(dm0)
            complete = True
            return result
        finally:
            if not complete:
                # A failed run may have left an incremental grid, single products or a
                # partially built fit. Do not retry on that state or publish stale results.
                for name in ("fit_lr", "fit_j", "_final_parts", "mo_coeff", "mo_energy", "mo_occ"):
                    obj = self.__dict__.pop(name, None)
                    if obj is not None and hasattr(obj, "close"):
                        obj.close()
                self._kref = self._kref_j = self._vref = None
                self._kref_uks = self._vref_uks = None
                self._kref_pending = self._kref_j_pending = self._vref_pending = False
                self._kref_uks_pending = self._vref_uks_pending = False
                self.converged = False
                self.used_thc = False
                self.timings.clear()
                self.response_layout.clear()
                self.e_tot = self.e_scf = self.e_base = self.e_x_lr_hf = self.e_x_sr_hf = np.nan
                self.e_c_rse = self.e_c_rse_resum = self.e_c_drpa = self.e_c_xring = np.nan
                self.e_c_os_lr = self.e_c_ss_lr = self.e_c_os_full = self.e_c_ss_full = np.nan
                self.e_c_sr_os = self.e_c_sr_ss = self.e_c_ueg = self.e_c_pure_sr = np.nan

    def _kernel(self, dm0):
        t_all = time.perf_counter()
        self.e_tot = np.nan
        self.converged = False
        self.used_thc = False
        if not hasattr(self, "fit_j"):
            self.build()
        elif not hasattr(self, "fit_lr"):
            # The pure-SR MP2 path releases the LR tensor to keep both fits inside the VRAM budget.
            self._build_lr()
            self.timings["df_lr_build"] = time.perf_counter() - t_all

        if self.mol.nelectron == 1:
            self._run_scf_one_electron()
            nocc = 1
            co = self.mo_coeff[:, :1]
            cv = self.mo_coeff[:, 1:]
            eo = self.mo_energy[:1]
            ev = self.mo_energy[1:]
            spin_factor = 1.0
            # Post-SCF exact CAM HF exchange (100% lr-HF + a_sr sr-HF)
            da = co @ co.T
            xs_sr = 1.0 - self.a_sr
            e_sr_2, _, v_sr_x = self.fit_j.vxc(None, self.sr_kind, xs_sr, 0.0, factors=co * np.sqrt(2.0), omega=self.omega)
            e_sr = 0.5 * e_sr_2
            k_lr = self._final_parts["k_lr"]
            k_full = self._final_parts["k_full"]
            if self.a_sr != 0.0 and k_full is None:
                k_full = self.fit_j.get_k_factors(co)
            self.e_x_lr_hf = -0.5 * float(np.einsum("ij,ji->", da, k_lr))
            e_k_full = -0.5 * float(np.einsum("ij,ji->", da, k_full)) if k_full is not None else 0.0
            self.e_x_sr_hf = self.a_sr * (e_k_full - self.e_x_lr_hf)
            e_x_cam = self.a_sr * e_k_full + (1.0 - self.a_sr) * self.e_x_lr_hf
            e_base = float(np.einsum("ij,ji->", da, self.h)) + 0.5 * float(np.einsum("ij,ji->", da, self._final_parts["j"])) + e_sr + e_x_cam + self.mol.energy_nuc()
            f_rsh = self.h + self._final_parts["j"] + v_sr_x - (1.0 - self.a_sr) * k_lr
            if k_full is not None:
                f_rsh = f_rsh - self.a_sr * k_full
            if self.neural_xc_hook is not None:
                e_base += self._final_parts["e_nl"]
                f_rsh += self._final_parts["v_nl"]
            t_rse0 = time.perf_counter()
            if self.corr_orbitals == "semicanonical":
                self.e_c_rse, self.e_c_rse_resum, co, cv, eo, ev = compute_rse_spin(
                    f_rsh, self.mo_coeff, 1, return_orbitals=True, rse_mode=self.rse_mode)
            else:
                self.e_c_rse, self.e_c_rse_resum = compute_rse_spin(
                    f_rsh, self.mo_coeff, 1, rse_mode=self.rse_mode)
            self.timings["rse"] = time.perf_counter() - t_rse0
            self._eval_vv10(co)
        elif self.unrestricted:
            self._run_scf_uks(dm0=dm0)
            na, nb = self.mol.nelec
            ca_all, cb_all = self.mo_coeff
            ea_all, eb_all = self.mo_energy
            co_a, cv_a = ca_all[:, :na], ca_all[:, na:]
            co_b, cv_b = cb_all[:, :nb], cb_all[:, nb:]
            eo_a, ev_a = ea_all[:na], ea_all[na:]
            eo_b, ev_b = eb_all[:nb], eb_all[nb:]
            nao = self.mol.nao
            dm_a = co_a @ co_a.T if na > 0 else np.zeros((nao, nao))
            dm_b = co_b @ co_b.T if nb > 0 else np.zeros((nao, nao))
            parts = self._final_parts
            self.e_x_lr_hf = parts["e_k_lr"]
            k_full_a, k_full_b = parts["k_full_a"], parts["k_full_b"]
            e_k_full = parts["e_k_full"]
            if self.a_sr != self.a_sr_scf:
                if self.a_sr != 0.0 and k_full_a is None:
                    k_full_a = self.fit_j.get_k_factors(co_a) if na > 0 else np.zeros((nao, nao))
                    k_full_b = self.fit_j.get_k_factors(co_b) if nb > 0 else np.zeros((nao, nao))
                    e_k_full = -0.5 * (float(np.einsum("ij,ji->", dm_a, k_full_a)) +
                                       float(np.einsum("ij,ji->", dm_b, k_full_b)))
                e_sr_tgt, _, v_sr_a, v_sr_b = self.fit_j.vxc_uks_rs(
                    None, None, self.sr_kind, 1.0 - self.a_sr, self.c_sr_scale,
                    factors_a=co_a, factors_b=co_b, omega=self.omega,
                )
            else:
                e_sr_tgt = parts["e_sr"]
                v_sr_a, v_sr_b = parts["v_sr_a"], parts["v_sr_b"]
            self.e_x_sr_hf = self.a_sr * (e_k_full - self.e_x_lr_hf)
            e_x_cam = self.a_sr * e_k_full + (1.0 - self.a_sr) * self.e_x_lr_hf
            e_base = (float(np.einsum("ij,ji->", dm_a + dm_b, self.h)) + parts["e_j"] +
                      e_sr_tgt + e_x_cam + self.mol.energy_nuc())

            t_rse0 = time.perf_counter()
            f_rsh_a = self.h + parts["j"] + v_sr_a - (1.0 - self.a_sr) * parts["k_lr_a"]
            f_rsh_b = self.h + parts["j"] + v_sr_b - (1.0 - self.a_sr) * parts["k_lr_b"]
            if k_full_a is not None:
                f_rsh_a = f_rsh_a - self.a_sr * k_full_a
                f_rsh_b = f_rsh_b - self.a_sr * k_full_b
            if self.neural_xc_hook is not None:
                e_base += parts["e_nl"]
                f_rsh_a += parts["v_nl_a"]
                f_rsh_b += parts["v_nl_b"]
            if parts.get("v_solv") is not None:
                e_base += parts["e_solv"]
                f_rsh_a += parts["v_solv"]
                f_rsh_b += parts["v_solv"]
            # For Guest-Saunders ROKS, mo_energy holds effective pseudo-Fock eigenvalues, so post-SCF
            # correlation must always use semicanonical spin-orbitals (Knowles et al., CPL 186, 130 (1991)).
            if self.corr_orbitals == "semicanonical" or self.restricted_open:
                ra, ra_res, co_a, cv_a, eo_a, ev_a = compute_rse_spin(
                    f_rsh_a, ca_all, na, return_orbitals=True, rse_mode=self.rse_mode)
                if nb > 0:
                    rb, rb_res, co_b, cv_b, eo_b, ev_b = compute_rse_spin(
                        f_rsh_b, cb_all, nb, return_orbitals=True, rse_mode=self.rse_mode)
                else:
                    rb = rb_res = 0.0
            else:
                ra, ra_res = compute_rse_spin(f_rsh_a, ca_all, na, rse_mode=self.rse_mode)
                rb, rb_res = compute_rse_spin(f_rsh_b, cb_all, nb, rse_mode=self.rse_mode) if nb > 0 else (0.0, 0.0)
            self.e_c_rse = ra + rb
            self.e_c_rse_resum = ra_res + rb_res
            self.timings["rse"] = time.perf_counter() - t_rse0
            tot_fac = np.hstack([co_a, co_b]) if nb > 0 else co_a
            self._eval_vv10(tot_fac)

            # Frozen-core slicing per spin channel (never unfreeze core orbitals on closed-shell cations)
            if self.ncore is not None:
                ncore = max(0, self.ncore)
            else:
                ncore = num_core_orbitals(self.mol) if self.frozen_core else 0
            ncore_a = min(ncore, na)
            ncore_b = min(ncore, nb)
            co_a_c, eo_a_c = co_a[:, ncore_a:], eo_a[ncore_a:]
            co_b_c, eo_b_c = co_b[:, ncore_b:], eo_b[ncore_b:]
            if eo_a_c.size == 0 and eo_b_c.size == 0:
                self.e_c_drpa = self.e_c_xring = self.e_c_sr_os = self.e_c_sr_ss = 0.0
                self.e_c_os_lr = self.e_c_ss_lr = self.e_c_os_full = self.e_c_ss_full = 0.0
                self.e_base = e_base
                rse_used = self.e_c_rse_resum if self.rse_mode == "resum" else self.e_c_rse
                self.e_tot = e_base + rse_used + self.e_c_vv10
                self.timings["total"] = time.perf_counter() - t_all
                return self.e_tot

            gaps_min, gaps_max = [], []
            if eo_a_c.size and ev_a.size:
                gaps_min.append(float(ev_a[0] - eo_a_c[-1]))
                gaps_max.append(float(ev_a[-1] - eo_a_c[0]))
            if eo_b_c.size and ev_b.size:
                gaps_min.append(float(ev_b[0] - eo_b_c[-1]))
                gaps_max.append(float(ev_b[-1] - eo_b_c[0]))
            if not gaps_min or min(gaps_min) <= 1e-14:
                raise ValueError("TenXC UKS correlation requires virtual orbitals and a positive excitation gap")
            dmin, dmax = min(gaps_min), max(gaps_max)
            omegas, weights = imaginary_freq_quadrature(self.nomega, dmin, dmax)
            xmode = self._XRING_MODES[self.xring]
            rpa_slices = -1 if self.rpa_f32 else self.rpa_ozaki_slices
            mp2_slices = rpa_slices

            def response_uks(stage, fit, nodes, wt, mode, slices):
                energy, exchange, timing = fit.ri_drpa_uks(
                    co_a_c, cv_a, eo_a_c, ev_a, co_b_c, cv_b, eo_b_c, ev_b,
                    nodes, wt, xring_mode=mode, ozaki_slices=slices,
                    response_gpus=self.response_gpus, reg_kind=self._reg_kind, reg_param=self._reg_param,
                )
                if self.response_gpus is not None:
                    self.response_layout[stage] = timing.pop("response_layout")
                return energy, exchange, timing

            fit_corr_lr = self.fit_lr
            fit_corr_full = self.fit_j
            owned_corr_fits = []
            if self.auxmol_corr is not None:
                from .gto import DensityFit
                fit_corr_lr = fit_corr_full = None
                for name in ("fit_lr", "fit_j"):
                    fit = self.__dict__.pop(name, None)
                    if fit is not None and hasattr(fit, "close"):
                        fit.close()
                self._on_grid = None
                t_cf0 = time.perf_counter()
                aux_corr_lr = prune_auxmol_lr(self.auxmol_corr, self.omega, self.lr_prune)
                fit_corr_lr = DensityFit(self.mol, aux_corr_lr, fit_method="dense", gpus=self._fit_gpus,
                                         omega=self.omega, lindep=self.lindep_lr, grid_gib=0.0,
                                         compress=self.lr_compress, _require_stored=True, _need_cubic=False)
                owned_corr_fits.append(fit_corr_lr)
                self.timings["df_corr_lr_build"] = time.perf_counter() - t_cf0

            try:
                self.e_c_sr_os = self.e_c_sr_ss = 0.0
                self.e_c_os_lr = self.e_c_ss_lr = self.e_c_os_full = self.e_c_ss_full = 0.0
                need_mp2 = (self.c_sr_os != 0.0 or self.c_sr_ss != 0.0 or self.mp2_exact)
                nocc_act_u = max(int(eo_a_c.size), int(eo_b_c.size))
                nvirt_act_u = max(int(ev_a.size), int(ev_b.size))
                naux_est_u = (
                    fit_corr_full.naux if fit_corr_full is not None
                    else (self.auxmol_corr.nao if self.auxmol_corr is not None else 0)
                )
                use_thc = self._should_use_thc(fit_corr_lr, nocc_act_u, nvirt_act_u, naux_est=naux_est_u)
                if use_thc:
                    from .gto import DensityFit, ThcFit

                    self.used_thc = True
                    need_thc_sr = need_mp2 and self.sr_mp2_mode == "sr_cross"
                    if need_thc_sr and self.auxmol_corr is not None and fit_corr_full is None:
                        t_cf1 = time.perf_counter()
                        fit_corr_full = DensityFit(self.mol, self.auxmol_corr, fit_method="dense",
                                                   gpus=self._fit_gpus, omega=0.0, grid_gib=0.0,
                                                   _require_stored=True, _need_cubic=False, _unpack_mb=512)
                        owned_corr_fits.append(fit_corr_full)
                        self.timings["df_corr_full_build"] = time.perf_counter() - t_cf1
                    t_thc0 = time.perf_counter()
                    thc = ThcFit(
                        fit_corr_lr,
                        fit_full=fit_corr_full if need_thc_sr else None,
                        sr_omega=0.0,  # sr_cross uses exact unclipped Z_full - Z_lr; skip unused sparse pair sort
                    )
                    self.timings["thc_build"] = time.perf_counter() - t_thc0
                    try:
                        t_rpa0 = time.perf_counter()
                        self.e_c_drpa, self.e_c_xring, rpa_t = thc.lr_rpa_xring_uks(
                            co_a_c, cv_a, eo_a_c, ev_a, co_b_c, cv_b, eo_b_c, ev_b,
                            omegas, weights, xring_mode=xmode, use_f32=self.rpa_f32,
                            response_gpus=self.response_gpus,
                        )
                        self.timings["rpa_total"] = time.perf_counter() - t_rpa0
                        if self.response_gpus is not None and "response_layout" in rpa_t:
                            self.response_layout["rpa"] = rpa_t.pop("response_layout")
                        for k, v in rpa_t.items():
                            if k not in ("ec_os_mp2", "ec_ss_mp2"):
                                self.timings[f"rpa_{k}"] = v
                        if need_thc_sr:
                            t_sr0 = time.perf_counter()
                            ec_os_diff, ec_ss_diff, sr_t = thc.sr_cross_mp2_uks(
                                co_a_c, cv_a, eo_a_c, ev_a, co_b_c, cv_b, eo_b_c, ev_b,
                                reg_kind=self._reg_kind, reg_param=self._reg_param,
                                use_f32=self.rpa_f32, response_gpus=self.response_gpus,
                            )
                            self.timings["sr_mp2_total"] = time.perf_counter() - t_sr0
                            if self.response_gpus is not None and "response_layout" in sr_t:
                                self.response_layout["sr_cross"] = sr_t.pop("response_layout")
                            self.e_c_os_lr = float(rpa_t.get("ec_os_mp2", 0.0))
                            self.e_c_os_full = self.e_c_os_lr + float(ec_os_diff)
                            self.e_c_ss_lr = 0.0
                            self.e_c_ss_full = float(ec_ss_diff)
                            self.e_c_sr_os = self.c_sr_os * float(ec_os_diff)
                            self.e_c_sr_ss = self.c_sr_ss * float(ec_ss_diff)
                            for k, v in sr_t.items():
                                self.timings[f"sr_mp2_{k}"] = v
                    finally:
                        thc.close()
                    if need_mp2 and self.sr_mp2_mode == "sr":
                        from ._lib import release_cached_devices
                        from .gto import DensityFit

                        u_nodes = np.array([self.kappa if self._reg_kind == 1 else 0.0], dtype=float)
                        u_weights = np.array([1.0], dtype=float)
                        for f in owned_corr_fits:
                            f.close()
                        owned_corr_fits.clear()
                        fit_corr_lr = fit_corr_full = None
                        self.__dict__.pop("fit_lr", None)
                        release_cached_devices()
                        aux_sr = self.auxmol_corr if self.auxmol_corr is not None else self.auxmol_sr
                        fit_sr = DensityFit(self.mol, aux_sr, fit_method="dense", gpus=self._fit_gpus,
                                            omega=-self.omega, lindep=self.lindep_lr, grid_gib=1.0,
                                            _require_stored=True)
                        try:
                            ec_os_raw, ec_ss_raw, _ = response_uks(
                                "os_sr", fit_sr, u_nodes, u_weights, 7, mp2_slices)
                        finally:
                            fit_sr.close()
                            del fit_sr
                            release_cached_devices()
                        self.e_c_sr_os = self.c_sr_os * float(ec_os_raw)
                        self.e_c_sr_ss = self.c_sr_ss * float(ec_ss_raw)
                else:
                    use_df_sig2 = self._should_use_df_sigma2_os(fit_corr_lr, need_mp2)
                    fuse_lr_mp2 = (
                        need_mp2 and self.sr_mp2_mode == "sr_cross"
                        and (rpa_slices == mp2_slices) and (not use_df_sig2)
                    )
                    t_rpa0 = time.perf_counter()
                    if fuse_lr_mp2 and xmode == 0:
                        om_fused = np.append(omegas, self.kappa if self._reg_kind == 1 else 0.0)
                        wt_fused = np.append(weights, 0.0)
                        self.e_c_drpa, _, rpa_t = response_uks("rpa", fit_corr_lr, om_fused, wt_fused, 8, rpa_slices)
                        self.e_c_xring = 0.0
                        ec_os_lr = float(rpa_t.get("ec_os_mp2", 0.0))
                        ec_ss_lr = float(rpa_t.get("ec_ss_mp2", 0.0))
                    elif fuse_lr_mp2 and xmode in (1, 2):
                        self.e_c_drpa, self.e_c_xring, rpa_t = response_uks(
                            "rpa", fit_corr_lr, omegas, weights, 8 + xmode, rpa_slices)
                        ec_os_lr = float(rpa_t.get("ec_os_mp2", 0.0))
                        ec_ss_lr = float(rpa_t.get("ec_ss_mp2", 0.0))
                    else:
                        self.e_c_drpa, self.e_c_xring, rpa_t = response_uks(
                            "rpa", fit_corr_lr, omegas, weights, xmode, rpa_slices)
                    self.timings["rpa_total"] = time.perf_counter() - t_rpa0
                    for k, v in rpa_t.items():
                        if k not in ("ec_os_mp2", "ec_ss_mp2"):
                            self.timings[f"rpa_{k}"] = v

                    if need_mp2:
                        u_nodes = np.array([self.kappa if self._reg_kind == 1 else 0.0], dtype=float)
                        u_weights = np.array([1.0], dtype=float)
                        if self.sr_mp2_mode == "sr_cross":
                            t_sr0 = time.perf_counter()
                            if use_df_sig2:
                                ec_os_lr = fit_corr_lr.df_sigma2_os_mp2_uks(
                                    co_a_c, cv_a, eo_a_c, ev_a, co_b_c, cv_b, eo_b_c, ev_b,
                                    reg_kind=self._reg_kind, reg_param=self._reg_param,
                                    use_f32=self.rpa_f32, response_gpus=self.response_gpus,
                                )
                                ec_ss_lr = 0.0
                            elif not fuse_lr_mp2:
                                ec_os_lr, ec_ss_lr, _ = response_uks(
                                    "os_lr", fit_corr_lr, u_nodes, u_weights, 7, mp2_slices)
                            t_sr_lr = time.perf_counter()
                            if self.auxmol_corr is not None:
                                from .gto import DensityFit
                                for f in owned_corr_fits:
                                    f.close()
                                owned_corr_fits.clear()
                                fit_corr_lr = None
                                t_cf1 = time.perf_counter()
                                fit_corr_full = DensityFit(self.mol, self.auxmol_corr, fit_method="dense",
                                                           gpus=self._fit_gpus, omega=0.0, grid_gib=0.0,
                                                           _require_stored=True, _need_cubic=False)
                                owned_corr_fits.append(fit_corr_full)
                                self.timings["df_corr_full_build"] = time.perf_counter() - t_cf1
                            t_sr_f0 = time.perf_counter()
                            if use_df_sig2:
                                ec_os_full = fit_corr_full.df_sigma2_os_mp2_uks(
                                    co_a_c, cv_a, eo_a_c, ev_a, co_b_c, cv_b, eo_b_c, ev_b,
                                    reg_kind=self._reg_kind, reg_param=self._reg_param,
                                    use_f32=self.rpa_f32, response_gpus=self.response_gpus,
                                )
                                ec_ss_full = 0.0
                            else:
                                ec_os_full, ec_ss_full, sr_t = response_uks(
                                    "os_full", fit_corr_full, u_nodes, u_weights, 7, mp2_slices)
                            t_sr1 = time.perf_counter()
                            self.e_c_os_lr, self.e_c_ss_lr = float(ec_os_lr), float(ec_ss_lr)
                            self.e_c_os_full, self.e_c_ss_full = float(ec_os_full), float(ec_ss_full)
                            self.e_c_sr_os = self.c_sr_os * (ec_os_full - ec_os_lr)
                            self.e_c_sr_ss = self.c_sr_ss * (ec_ss_full - ec_ss_lr)
                            self.timings["sr_mp2_total"] = (t_sr_lr - t_sr0) + (t_sr1 - t_sr_f0)
                        else:
                            from ._lib import release_cached_devices
                            from .gto import DensityFit
                            for f in owned_corr_fits:
                                f.close()
                            owned_corr_fits.clear()
                            fit_corr_lr = fit_corr_full = None
                            self.__dict__.pop("fit_lr", None)
                            release_cached_devices()
                            aux_sr = self.auxmol_corr if self.auxmol_corr is not None else self.auxmol_sr
                            fit_sr = DensityFit(self.mol, aux_sr, fit_method="dense", gpus=self._fit_gpus,
                                                omega=-self.omega, lindep=self.lindep_lr, grid_gib=1.0,
                                                _require_stored=True)
                            try:
                                ec_os_raw, ec_ss_raw, _ = response_uks(
                                    "os_sr", fit_sr, u_nodes, u_weights, 7, mp2_slices)
                            finally:
                                fit_sr.close()
                                del fit_sr
                                release_cached_devices()
                            self.e_c_sr_os = self.c_sr_os * float(ec_os_raw)
                            self.e_c_sr_ss = self.c_sr_ss * float(ec_ss_raw)
            finally:
                for f in owned_corr_fits:
                    f.close()
                fit_corr_lr = fit_corr_full = None
                owned_corr_fits.clear()
                if self.auxmol_corr is not None:
                    from ._lib import release_cached_devices
                    release_cached_devices()

            self.e_base = e_base
            rse_used = self.e_c_rse_resum if self.rse_mode == "resum" else self.e_c_rse
            self.e_tot = e_base + rse_used + self.e_c_drpa + self.e_c_xring + self.e_c_sr_os + self.e_c_sr_ss + self.e_c_vv10
            if not np.isfinite(self.e_tot):
                raise FloatingPointError("TenXC UKS produced a nonfinite total energy")
            self.timings["total"] = time.perf_counter() - t_all
            return self.e_tot
        else:
            self._run_scf_closed(dm0=dm0)
            nocc = self.mol.nelectron // 2
            co = self.mo_coeff[:, :nocc]
            cv = self.mo_coeff[:, nocc:]
            eo = self.mo_energy[:nocc]
            ev = self.mo_energy[nocc:]
            spin_factor = 2.0

            # Post-SCF exact CAM HF exchange (100% lr-HF + a_sr sr-HF) + short-range energy on converged orbitals
            co_s2 = co * np.sqrt(2.0)
            self._eval_vv10(co_s2)
            dm = co_s2 @ co_s2.T
            parts = self._final_parts
            self.e_x_lr_hf = parts["e_k_lr"]
            k_full = parts["k_full"]
            e_k_full = parts["e_k_full"]
            if self.a_sr != self.a_sr_scf:
                if self.a_sr != 0.0 and k_full is None:
                    k_full = self.fit_j.get_k_factors(co_s2)
                    e_k_full = -0.25 * float(np.einsum("ij,ji->", dm, k_full))
                if self._screened:
                    e_sr_tgt, v_sr_tgt, self.e_c_ueg = self.fit_j._screened_target(co_s2)
                else:
                    e_sr_tgt, _, v_sr_tgt = self.fit_j.vxc(
                        None, self.sr_kind, 1.0 - self.a_sr, self.c_sr_scale, factors=co_s2, omega=self.omega
                    )
            else:
                e_sr_tgt = parts["e_sr"]
                v_sr_tgt = parts["v_sr"]
            self.e_x_sr_hf = self.a_sr * (e_k_full - self.e_x_lr_hf)
            e_x_cam = self.a_sr * e_k_full + (1.0 - self.a_sr) * self.e_x_lr_hf
            e_base = float(np.einsum("ij,ji->", dm, self.h)) + parts["e_j"] + e_sr_tgt + e_x_cam + self.mol.energy_nuc()

            # Semi-canonical rSE against full target CAM-RSH Fock operator (a_lr = 1.0, target a_sr)
            t_rse0 = time.perf_counter()
            f_rsh = self.h + parts["j"] + v_sr_tgt - 0.5 * (1.0 - self.a_sr) * parts["k_lr"]
            if k_full is not None:
                f_rsh = f_rsh - 0.5 * self.a_sr * k_full
            if self.neural_xc_hook is not None:
                e_base += parts["e_nl"]
                f_rsh += parts["v_nl"]
            if parts.get("v_solv") is not None:
                e_base += parts["e_solv"]
                f_rsh += parts["v_solv"]
            if self.corr_orbitals == "semicanonical":
                self.e_c_rse, self.e_c_rse_resum, co, cv, eo, ev = compute_rse_closed_shell(
                    f_rsh, self.mo_coeff, nocc, return_orbitals=True, rse_mode=self.rse_mode)
            else:
                self.e_c_rse, self.e_c_rse_resum = compute_rse_closed_shell(
                    f_rsh, self.mo_coeff, nocc, rse_mode=self.rse_mode)
            self.timings["rse"] = time.perf_counter() - t_rse0

        # Optional frozen-core slicing for post-SCF correlation (lr-dRPA + OS/SS-MP2)
        if self.ncore is not None:
            ncore = max(0, self.ncore)
        else:
            ncore = num_core_orbitals(self.mol) if self.frozen_core else 0
        ncore = min(ncore, nocc)
        co_corr = co[:, ncore:]
        eo_corr = eo[ncore:]
        if eo_corr.size == 0:
            self.e_c_drpa = self.e_c_xring = self.e_c_sr_os = self.e_c_sr_ss = 0.0
            self.e_c_os_lr = self.e_c_ss_lr = self.e_c_os_full = self.e_c_ss_full = 0.0
            self.e_base = e_base
            rse_used = self.e_c_rse_resum if self.rse_mode == "resum" else self.e_c_rse
            self.e_tot = e_base + rse_used
            self.timings["total"] = time.perf_counter() - t_all
            return self.e_tot

        # GPU Sylvester RI-lr-dRPA (+ optional AC-SOSEX / AXK, plus free ec_os_lr in mode 0)
        if len(ev) == 0 or not ev[0] - eo_corr[-1] > 1e-14:
            raise ValueError("TenXC correlation requires virtual orbitals and a positive excitation gap")
        dmin = float(ev[0] - eo_corr[-1])
        dmax = float(ev[-1] - eo_corr[0])
        omegas, weights = imaginary_freq_quadrature(self.nomega, dmin, dmax)
        xmode = self._XRING_MODES[self.xring]
        rpa_slices = -1 if self.rpa_f32 else self.rpa_ozaki_slices
        mp2_slices = rpa_slices

        def response(stage, fit, nodes, wt, mode, slices):
            energy, exchange, timing = fit.ri_drpa(
                co_corr, cv, eo_corr, ev, nodes, wt, spin_factor=spin_factor, xring_mode=mode,
                ozaki_slices=slices, response_gpus=self.response_gpus,
                reg_kind=self._reg_kind, reg_param=self._reg_param,
            )
            if self.response_gpus is not None:
                self.response_layout[stage] = timing.pop("response_layout")
            return energy, exchange, timing

        # Optional decoupled correlation auxiliary fits (e.g. def2-tzvp-rifit instead of jkfit)
        fit_corr_lr = self.fit_lr
        fit_corr_full = self.fit_j
        owned_corr_fits = []
        if self.auxmol_corr is not None:
            # Release SCF DF fits and grid buffers (retaining warm pooled cuBLAS/cuSOLVER handles)
            # before allocating separate correlation fits so large molecules stay inside GPU VRAM.
            from .gto import DensityFit
            fit_corr_lr = None
            fit_corr_full = None
            for name in ("fit_lr", "fit_j"):
                fit = self.__dict__.pop(name, None)
                if fit is not None and hasattr(fit, "close"):
                    fit.close()
            self._on_grid = None
            t_cf0 = time.perf_counter()
            aux_corr_lr = prune_auxmol_lr(self.auxmol_corr, self.omega, self.lr_prune)
            fit_corr_lr = DensityFit(self.mol, aux_corr_lr, fit_method="dense", gpus=self._fit_gpus, omega=self.omega,
                                     lindep=self.lindep_lr, grid_gib=0.0, compress=self.lr_compress,
                                     _require_stored=True, _need_cubic=False)
            owned_corr_fits.append(fit_corr_lr)
            self.timings["df_corr_lr_build"] = time.perf_counter() - t_cf0

        try:
            need_mp2 = (self.c_sr_os != 0.0 or self.c_sr_ss != 0.0 or self.mp2_exact) and self.mol.nelectron > 1
            naux_est_r = (
                fit_corr_full.naux if fit_corr_full is not None
                else (self.auxmol_corr.nao if self.auxmol_corr is not None else 0)
            )
            use_thc = self._should_use_thc(fit_corr_lr, int(eo_corr.size), int(ev.size), naux_est=naux_est_r)
            self.e_c_sr_os = 0.0
            self.e_c_sr_ss = 0.0
            self.e_c_os_lr = 0.0
            self.e_c_ss_lr = 0.0
            self.e_c_os_full = 0.0
            self.e_c_ss_full = 0.0

            if use_thc:
                from .gto import DensityFit, ThcFit

                self.used_thc = True
                need_thc_sr = need_mp2 and self.sr_mp2_mode == "sr_cross"
                if need_thc_sr and self.auxmol_corr is not None and fit_corr_full is None:
                    t_cf1 = time.perf_counter()
                    fit_corr_full = DensityFit(self.mol, self.auxmol_corr, fit_method="dense",
                                               gpus=self._fit_gpus, omega=0.0, grid_gib=0.0, _require_stored=True,
                                               _need_cubic=False, _unpack_mb=512)
                    owned_corr_fits.append(fit_corr_full)
                    self.timings["df_corr_full_build"] = time.perf_counter() - t_cf1
                t_thc0 = time.perf_counter()
                thc = ThcFit(
                    fit_corr_lr,
                    fit_full=fit_corr_full if need_thc_sr else None,
                    sr_omega=0.0,  # sr_cross uses exact unclipped Z_full - Z_lr; skip unused sparse pair sort
                )
                self.timings["thc_build"] = time.perf_counter() - t_thc0
                try:
                    t_rpa0 = time.perf_counter()
                    self.e_c_drpa, self.e_c_xring, rpa_t = thc.lr_rpa_xring(
                        co_corr, cv, eo_corr, ev, omegas, weights, spin_factor=spin_factor,
                        xring_mode=xmode, use_f32=self.rpa_f32, response_gpus=self.response_gpus,
                    )
                    self.timings["rpa_total"] = time.perf_counter() - t_rpa0
                    if self.response_gpus is not None and "response_layout" in rpa_t:
                        self.response_layout["rpa"] = rpa_t.pop("response_layout")
                    self.e_c_os_lr = float(rpa_t.get("ec_os_mp2", 0.0))
                    for k, v in rpa_t.items():
                        if k not in ("ec_os_mp2", "ec_ss_mp2"):
                            self.timings[f"rpa_{k}"] = v
                    if need_thc_sr:
                        t_sr0 = time.perf_counter()
                        ec_os_diff, ec_ss_diff, sr_t = thc.sr_cross_mp2(
                            co_corr, cv, eo_corr, ev, reg_kind=self._reg_kind, reg_param=self._reg_param,
                            spin_factor=spin_factor, use_f32=self.rpa_f32, response_gpus=self.response_gpus,
                        )
                        self.timings["sr_mp2_total"] = time.perf_counter() - t_sr0
                        if self.response_gpus is not None and "response_layout" in sr_t:
                            self.response_layout["sr_cross"] = sr_t.pop("response_layout")
                        self.e_c_os_full = self.e_c_os_lr + float(ec_os_diff)
                        self.e_c_ss_lr = 0.0
                        self.e_c_ss_full = float(ec_ss_diff)
                        self.e_c_sr_os = self.c_sr_os * float(ec_os_diff)
                        self.e_c_sr_ss = self.c_sr_ss * float(ec_ss_diff)
                        self.timings["df_sr_build"] = 0.0
                        for k, v in sr_t.items():
                            self.timings[f"sr_mp2_{k}"] = v
                finally:
                    thc.close()
                if need_mp2 and self.sr_mp2_mode == "sr":
                    if self.mp2_exact:
                        u_nodes = np.array([self.kappa if self._reg_kind == 1 else 0.0], dtype=float)
                        u_weights = np.array([1.0], dtype=float)
                        mp2_mode = 7
                    elif self.kappa > 0.0:
                        u_nodes, u_weights = kappa_laplace_quadrature(max(4, self.n_laplace // 2), kappa=self.kappa)
                        mp2_mode = 4
                    elif self.n_laplace > 0:
                        u_nodes, u_weights = laplace_quadrature(self.n_laplace, dmin, dmax)
                        mp2_mode = 4
                    else:
                        u_nodes, u_weights = omegas, weights
                        mp2_mode = 3
                    from ._lib import release_cached_devices
                    from .gto import DensityFit
                    for f in owned_corr_fits:
                        f.close()
                    owned_corr_fits.clear()
                    fit_corr_lr = None
                    fit_corr_full = None
                    self.__dict__.pop("fit_lr", None)
                    release_cached_devices()
                    t_sr0 = time.perf_counter()
                    aux_sr = self.auxmol_corr if self.auxmol_corr is not None else self.auxmol_sr
                    fit_sr = DensityFit(self.mol, aux_sr, fit_method="dense", gpus=self._fit_gpus, omega=-self.omega,
                                        lindep=self.lindep_lr, grid_gib=1.0, _require_stored=True)
                    t_sr1 = time.perf_counter()
                    try:
                        ec_os_raw, ec_ss_raw, sr_t = response("os_sr", fit_sr, u_nodes, u_weights, mp2_mode, mp2_slices)
                    finally:
                        fit_sr.close()
                        del fit_sr
                        release_cached_devices()
                    t_sr2 = time.perf_counter()
                    self.e_c_sr_os = self.c_sr_os * ec_os_raw
                    self.e_c_sr_ss = self.c_sr_ss * ec_ss_raw
                    self.timings["df_sr_build"] = t_sr1 - t_sr0
                    self.timings["sr_mp2_total"] = t_sr2 - t_sr1
                    for k, v in sr_t.items():
                        if k not in ("ec_os_mp2", "ec_ss_mp2"):
                            self.timings[f"sr_mp2_{k}"] = v
            else:
                use_df_sig2 = self._should_use_df_sigma2_os(fit_corr_lr, need_mp2)
                fuse_lr_mp2 = (
                    need_mp2 and self.mp2_exact and self.sr_mp2_mode == "sr_cross"
                    and (not self._screened) and (rpa_slices == mp2_slices) and (not use_df_sig2)
                )
                t_rpa0 = time.perf_counter()
                if fuse_lr_mp2 and xmode == 0:
                    om_fused = np.append(omegas, self.kappa if self._reg_kind == 1 else 0.0)
                    wt_fused = np.append(weights, 0.0)
                    self.e_c_drpa, _, rpa_t = response(
                        "rpa", fit_corr_lr, om_fused, wt_fused, 8, rpa_slices)
                    self.e_c_xring = 0.0
                    self.e_c_os_lr = float(rpa_t.get("ec_os_mp2", 0.0))
                    ec_ss_lr_fused = float(rpa_t.get("ec_ss_mp2", 0.0))
                elif fuse_lr_mp2 and xmode in (1, 2):
                    self.e_c_drpa, self.e_c_xring, rpa_t = response(
                        "rpa", fit_corr_lr, omegas, weights, 8 + xmode, rpa_slices)
                    self.e_c_os_lr = float(rpa_t.get("ec_os_mp2", 0.0))
                    ec_ss_lr_fused = float(rpa_t.get("ec_ss_mp2", 0.0))
                else:
                    self.e_c_drpa, self.e_c_xring, rpa_t = response(
                        "rpa", fit_corr_lr, omegas, weights, 5 if self._screened else xmode, rpa_slices)
                    self.e_c_os_lr = float(rpa_t.get("ec_os_mp2", 0.0))
                self.timings["rpa_total"] = time.perf_counter() - t_rpa0
                for k, v in rpa_t.items():
                    if k not in ("ec_os_mp2", "ec_ss_mp2"):
                        self.timings[f"rpa_{k}"] = v

                # Lever 2 / Upgraded sr+cross & kappa/sigma2-OS/SS-MP2 on GPU
                if need_mp2:
                    if self.mp2_exact:
                        u_nodes = np.array([self.kappa if self._reg_kind == 1 else 0.0], dtype=float)
                        u_weights = np.array([1.0], dtype=float)
                        mp2_mode = 7
                    elif self.kappa > 0.0:
                        u_nodes, u_weights = kappa_laplace_quadrature(max(4, self.n_laplace // 2), kappa=self.kappa)
                        mp2_mode = 4
                    elif self.n_laplace > 0:
                        u_nodes, u_weights = laplace_quadrature(self.n_laplace, dmin, dmax)
                        mp2_mode = 4
                    else:
                        u_nodes, u_weights = omegas, weights
                        mp2_mode = 3

                    if self.sr_mp2_mode == "sr_cross":
                        t_sr0 = time.perf_counter()
                        if use_df_sig2:
                            ec_os_lr = fit_corr_lr.df_sigma2_os_mp2(
                                co_corr, cv, eo_corr, ev, reg_kind=self._reg_kind, reg_param=self._reg_param,
                                use_f32=self.rpa_f32, response_gpus=self.response_gpus,
                            )
                            ec_ss_lr = 0.0
                        elif fuse_lr_mp2:
                            ec_os_lr, ec_ss_lr = self.e_c_os_lr, ec_ss_lr_fused
                        elif self.mp2_exact or self.kappa > 0.0 or xmode != 0:
                            ec_os_lr, ec_ss_lr, _ = response("os_lr", fit_corr_lr, u_nodes, u_weights, mp2_mode,
                                                             mp2_slices)
                        else:
                            ec_os_lr, ec_ss_lr = self.e_c_os_lr, 0.0
                        t_sr_lr = time.perf_counter()
                        if self.auxmol_corr is not None:
                            from .gto import DensityFit
                            for f in owned_corr_fits:
                                f.close()
                            owned_corr_fits.clear()
                            fit_corr_lr = None
                            t_cf1 = time.perf_counter()
                            fit_corr_full = DensityFit(self.mol, self.auxmol_corr, fit_method="dense",
                                                       gpus=self._fit_gpus, omega=0.0, grid_gib=0.0,
                                                       _require_stored=True, _need_cubic=False)
                            owned_corr_fits.append(fit_corr_full)
                            self.timings["df_corr_full_build"] = time.perf_counter() - t_cf1
                        t_sr_full0 = time.perf_counter()
                        sr_t = {}
                        if use_df_sig2:
                            ec_os_full = fit_corr_full.df_sigma2_os_mp2(
                                co_corr, cv, eo_corr, ev, reg_kind=self._reg_kind, reg_param=self._reg_param,
                                use_f32=self.rpa_f32, response_gpus=self.response_gpus,
                            )
                            ec_ss_full = 0.0
                        else:
                            ec_os_full, ec_ss_full, sr_t = response("os_full", fit_corr_full, u_nodes, u_weights,
                                                                    mp2_mode, mp2_slices)
                        t_sr1 = time.perf_counter()
                        self.e_c_os_lr = float(ec_os_lr)
                        self.e_c_ss_lr = float(ec_ss_lr)
                        self.e_c_os_full = float(ec_os_full)
                        self.e_c_ss_full = float(ec_ss_full)
                        self.e_c_sr_os = self.c_sr_os * (ec_os_full - ec_os_lr)
                        self.e_c_sr_ss = self.c_sr_ss * (ec_ss_full - ec_ss_lr)
                        self.timings["df_sr_build"] = 0.0
                        self.timings["sr_mp2_total"] = (t_sr_lr - t_sr0) + (t_sr1 - t_sr_full0)
                        for k, v in sr_t.items():
                            if k not in ("ec_os_mp2", "ec_ss_mp2"):
                                self.timings[f"sr_mp2_{k}"] = v
                    if self.sr_mp2_mode == "sr" or self._screened:
                        # Unpruned pure erfc OS/SS. For the screened model this is the signed
                        # correction to the pure term only, not a rescaling of the cross term.
                        from ._lib import release_cached_devices
                        from .gto import DensityFit
                        for f in owned_corr_fits:
                            f.close()
                        owned_corr_fits.clear()
                        fit_corr_lr = None
                        fit_corr_full = None
                        self.__dict__.pop("fit_lr", None)
                        release_cached_devices()
                        t_sr0 = time.perf_counter()
                        aux_sr = self.auxmol_corr if self.auxmol_corr is not None else self.auxmol_sr
                        fit_sr = DensityFit(self.mol, aux_sr, fit_method="dense", gpus=self._fit_gpus,
                                            omega=-self.omega, lindep=self.lindep_lr,
                                            grid_gib=0.0 if self._screened else 1.0, _require_stored=True)
                        t_sr1 = time.perf_counter()
                        try:
                            ec_os_raw, ec_ss_raw, sr_t = response("os_sr", fit_sr, u_nodes, u_weights,
                                                                  6 if self._screened else mp2_mode, mp2_slices)
                        finally:
                            fit_sr.close()
                            del fit_sr
                            release_cached_devices()
                        t_sr2 = time.perf_counter()
                        if self._screened:
                            self.e_c_pure_sr = ec_os_raw
                        else:
                            self.e_c_sr_os = self.c_sr_os * ec_os_raw
                            self.e_c_sr_ss = self.c_sr_ss * ec_ss_raw
                        prefix = "pure_sr" if self._screened else "sr_mp2"
                        self.timings["df_sr_build"] = t_sr1 - t_sr0
                        self.timings[f"{prefix}_total"] = t_sr2 - t_sr1
                        for k, v in sr_t.items():
                            if k not in ("ec_os_mp2", "ec_ss_mp2"):
                                self.timings[f"{prefix}_{k}"] = v
        finally:
            for f in owned_corr_fits:
                f.close()
            fit_corr_lr = None
            fit_corr_full = None
            owned_corr_fits.clear()
            if self.auxmol_corr is not None:
                from ._lib import release_cached_devices
                release_cached_devices()

        self.e_base = e_base
        rse_used = self.e_c_rse_resum if self.rse_mode == "resum" else self.e_c_rse
        self.e_tot = e_base + rse_used + self.e_c_drpa + self.e_c_xring + self.e_c_sr_os + self.e_c_sr_ss + self.e_c_vv10
        if self._screened:
            self.e_tot += self.e_c_ueg + self.e_c_pure_sr
        if not np.isfinite(self.e_tot):
            raise FloatingPointError("TenXC produced a nonfinite total energy")
        self.timings["total"] = time.perf_counter() - t_all
        return self.e_tot
