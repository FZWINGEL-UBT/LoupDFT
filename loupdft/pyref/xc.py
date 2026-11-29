"""Exchange-correlation functionals written out by hand in NumPy (reference side).

Only energy densities are coded; first derivatives come from the complex-step method, which is exact to
rounding for these analytic formulas. Independent of the SymPy generator that writes the engine's kernels.
Arguments: spin densities ra, rb and gradient contractions saa, sab, sbb (arrays).
"""

from __future__ import annotations

import numpy as np

PI = np.pi
FUNCTIONALS = {"lda_pz": 0, "lda_pw": 1, "pbe": 2, "lda_pw_qe": 3, "pbe_qe": 4, "r2scan": 5}
MGGA = ("r2scan",)
LIBXC_NAMES = {"r2scan": "MGGA_X_R2SCAN,MGGA_C_R2SCAN"}

_PW0 = (0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294)
_PW1 = (0.01554535, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517)
_PWA = (0.0168869, 0.11125, 10.357, 3.6231, 0.88026, 0.49671)
_FZ0 = 1.709920934161365617563962776245
# Quantum ESPRESSO's amplitudes (the 1992 paper's digits) and rounded f''(0)
_PW0_QE = (0.031091,) + _PW0[1:]
_PW1_QE = (0.015545,) + _PW1[1:]
_PWA_QE = (0.016887,) + _PWA[1:]
_FZ0_QE = 1.709921
_BETA = 0.06672455060314922
_GAMMA = (1.0 - np.log(2.0)) / PI ** 2
_GAMMA_QE_SPIN = 0.031091  # Quantum ESPRESSO's pbec_spin (its pbec has _GAMMA): pbe_qe at nspin = 2
_KAPPA = 0.804
_MU = _BETA * PI ** 2 / 3.0


def _ex_lda(rho):
    return -0.75 * (3.0 / PI) ** (1.0 / 3.0) * rho ** (4.0 / 3.0)


def _ex_pbe(rho, sigma):
    kf = (3.0 * PI ** 2 * rho) ** (1.0 / 3.0)
    s2 = sigma / (4.0 * kf ** 2 * rho ** 2)
    return _ex_lda(rho) * (1.0 + _KAPPA - _KAPPA / (1.0 + _MU * s2 / _KAPPA))


def _pw_g(rs, A, a1, b1, b2, b3, b4):
    return -2.0 * A * (1.0 + a1 * rs) * np.log(1.0 + 1.0 / (2.0 * A * (b1 * np.sqrt(rs) + b2 * rs + b3 * rs ** 1.5 + b4 * rs ** 2)))


def _fz(z):
    return ((1.0 + z) ** (4.0 / 3.0) + (1.0 - z) ** (4.0 / 3.0) - 2.0) / (2.0 ** (4.0 / 3.0) - 2.0)


def _ec_pw(rs, z, qe):
    if qe:
        e0, e1, ma, fz0 = _pw_g(rs, *_PW0_QE), _pw_g(rs, *_PW1_QE), _pw_g(rs, *_PWA_QE), _FZ0_QE
    else:
        e0, e1, ma, fz0 = _pw_g(rs, *_PW0), _pw_g(rs, *_PW1), _pw_g(rs, *_PWA), _FZ0
    f = _fz(z)
    return e0 - ma * f / fz0 * (1.0 - z ** 4) + (e1 - e0) * f * z ** 4


def _ec_pz(rs, z):
    def branch(g, b1, b2, a, b, c, d):
        hi = g / (1.0 + b1 * np.sqrt(rs) + b2 * rs)
        lo = a * np.log(rs) + b + c * rs * np.log(rs) + d * rs
        return np.where(np.real(rs) >= 1.0, hi, lo)
    eu = branch(-0.1423, 1.0529, 0.3334, 0.0311, -0.048, 0.0020, -0.0116)
    ep = branch(-0.0843, 1.3981, 0.2611, 0.01555, -0.0269, 0.0007, -0.0048)
    return eu + _fz(z) * (ep - eu)


def energy(func: str, ra, rb, saa, sab, sbb, polarised=True):
    """Energy density per volume. Inputs may be complex (for the complex-step derivative).

    polarised: the two-spin kernel (nspin = 2); False for the unpolarised one, which differs for pbe_qe only
    (Quantum ESPRESSO's PBE correlation rounds gamma in its spin-polarised routine alone)."""
    ra, rb, saa, sab, sbb = (np.asarray(x) for x in (ra, rb, saa, sab, sbb))
    gga = func in ("pbe", "pbe_qe")
    rt = ra + rb
    z = (ra - rb) / rt
    rs = (3.0 / (4.0 * PI * rt)) ** (1.0 / 3.0)
    if gga:
        ex = 0.5 * (_ex_pbe(2.0 * ra, 4.0 * saa) + _ex_pbe(2.0 * rb, 4.0 * sbb))
    else:
        ex = 0.5 * (_ex_lda(2.0 * ra) + _ex_lda(2.0 * rb))
    if func == "lda_pz":
        ec = _ec_pz(rs, z)
    else:
        ec = _ec_pw(rs, z, func.endswith("_qe"))
    if gga:
        phi = 0.5 * ((1.0 + z) ** (2.0 / 3.0) + (1.0 - z) ** (2.0 / 3.0))
        kf = (3.0 * PI ** 2 * rt) ** (1.0 / 3.0)
        ks2 = 4.0 * kf / PI
        t2 = (saa + 2.0 * sab + sbb) / (4.0 * phi ** 2 * ks2 * rt ** 2)
        gam = _GAMMA_QE_SPIN if func == "pbe_qe" and polarised else _GAMMA
        bg = _BETA / gam
        A = bg / (np.exp(-ec / (gam * phi ** 3)) - 1.0)
        ec = ec + gam * phi ** 3 * np.log(1.0 + bg * t2 * (1.0 + A * t2) / (1.0 + A * t2 + A ** 2 * t2 ** 2))
    return ex + rt * ec


def evaluate_mgga(func: str, ra, rb, saa, sab, sbb, ta, tb):
    """(e, vra, vrb, vsaa, vsab, vsbb, vta, vtb) of a meta-GGA from Libxc (through PySCF's interface).

    Libxc is the reference for these functionals; nothing is coded by hand here. Note that Libxc clamps
    sigma_ss to 8 rho_s tau_s and switches off below its density threshold.
    """
    from pyscf.dft import libxc
    ra, rb, saa, sab, sbb, ta, tb = (np.asarray(x, dtype=float) for x in (ra, rb, saa, sab, sbb, ta, tb))
    z = np.zeros(len(ra))
    ga, gb = np.sqrt(saa), np.sqrt(sbb)
    ok = ga * gb > 0
    cos = np.clip(np.where(ok, sab / np.where(ok, ga * gb, 1.0), 1.0), -1.0, 1.0)
    rho_a = np.array([ra, ga, z, z, z, ta])
    rho_b = np.array([rb, gb * cos, gb * np.sqrt(1.0 - cos ** 2), z, z, tb])
    exc, vxc = libxc.eval_xc(LIBXC_NAMES[func], (rho_a, rho_b), spin=1, deriv=1)[:2]
    return (exc * (ra + rb), vxc[0][:, 0], vxc[0][:, 1], vxc[1][:, 0], vxc[1][:, 1], vxc[1][:, 2],
            vxc[3][:, 0], vxc[3][:, 1])


def evaluate(func: str, ra, rb, saa, sab, sbb, polarised=True):
    """(e, vra, vrb, vsaa, vsab, vsbb) by complex-step differentiation of `energy`."""
    args = [np.asarray(x, dtype=float) for x in (ra, rb, saa, sab, sbb)]
    e = np.real(energy(func, *args, polarised=polarised))
    out = [e]
    for i in range(5):
        h = 1e-30 * np.maximum(np.abs(args[i]), 1e-30)
        stepped = [a.astype(complex) for a in args]
        stepped[i] = stepped[i] + 1j * h
        out.append(np.imag(energy(func, *stepped, polarised=polarised)) / h)
    if func not in ("pbe", "pbe_qe"):
        out[3:] = [np.zeros_like(e)] * 3
    return tuple(out)
