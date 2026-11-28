"""Lattice, plane-wave spheres, radial transforms and spherical harmonics (reference side)."""

from __future__ import annotations

import itertools

import numpy as np
from scipy import special


def reciprocal(cell: np.ndarray) -> np.ndarray:
    """Rows b_i with a_i . b_j = 2 pi delta_ij."""
    return 2.0 * np.pi * np.linalg.inv(cell).T


def sphere(cell, k, q2max):
    """Miller indices m, Cartesian q = (k + m) B and |q|^2 for |q|^2 <= q2max, sorted by |q|^2."""
    B = reciprocal(cell)
    lens = np.linalg.norm(cell, axis=1)
    bound = np.sqrt(q2max) * lens / (2 * np.pi)
    rng = [range(int(np.floor(-bound[i] - k[i])) - 1, int(np.ceil(bound[i] - k[i])) + 2) for i in range(3)]
    m = np.array(list(itertools.product(*rng)), dtype=np.int64)
    q = (m + np.asarray(k)) @ B
    q2 = (q * q).sum(1)
    keep = q2 <= q2max
    m, q, q2 = m[keep], q[keep], q2[keep]
    order = np.lexsort((m[:, 2], m[:, 1], m[:, 0], q2))
    return m[order], q[order], q2[order]


def good_fft_order(n: int) -> int:
    while True:
        r = n
        for p in (2, 3, 5):
            while r % p == 0:
                r //= p
        if r == 1:
            return n
        n += 1


def fft_dims(miller) -> tuple:
    return tuple(good_fft_order(2 * int(np.abs(miller[:, a]).max()) + 1) for a in range(3))


def simpson(f, rab):
    """Simpson sum with weights rab = dr/di, as in Quantum ESPRESSO 7.x and DFTK: weights
    1, 4, 2, ..., 4, 1 (thirds) for an odd number of points; an even number ends with
    ..., 2/3, 15/12, 1, 5/12."""
    n = len(f)
    w = np.empty(n)
    w[0] = 1.0
    w[1::2] = 4.0
    w[2::2] = 2.0
    if n % 2 == 1:
        w[-1] = 1.0
    else:
        w[-3], w[-2], w[-1] = 4.0 - 0.25, 3.0, 1.25
    return float(np.sum(w * f * rab) / 3.0)


def sph_bessel(l, x):
    return special.spherical_jn(l, x)


def real_ylm(l: int, vecs: np.ndarray) -> np.ndarray:
    """Real spherical harmonics Y_lm of the directions of `vecs`, shape (n, 2l+1), m = -l..l.
    Built from SciPy's complex harmonics (zero vectors point along z)."""
    v = np.asarray(vecs, dtype=float)
    n = np.linalg.norm(v, axis=1)
    safe = np.where(n > 0, n, 1.0)
    theta = np.arccos(np.clip(np.where(n > 0, v[:, 2] / safe, 1.0), -1.0, 1.0))  # polar
    phi = np.arctan2(v[:, 1], v[:, 0])  # azimuth
    out = np.zeros((len(v), 2 * l + 1))
    for m in range(0, l + 1):
        y = special.sph_harm_y(l, m, theta, phi) if hasattr(special, "sph_harm_y") else special.sph_harm(m, l, phi, theta)
        if m == 0:
            out[:, l] = y.real
        else:
            out[:, l + m] = np.sqrt(2.0) * (-1) ** m * y.real
            out[:, l - m] = np.sqrt(2.0) * (-1) ** m * y.imag
    return out


# ---- radial transforms of pseudopotential data (definitions as in the engine's FormFactors) ----

def vloc_sr(u, q):
    """int (r V + Z erf(r)) sin(q r)/q dr over the msh points."""
    n = u.msh
    r = u.r[:n]
    return simpson((r * u.vloc[:n] + u.zval * special.erf(r)) * r * sph_bessel(0, q * r), u.rab[:n])


def vloc_g0(u):
    n = u.msh
    r = u.r[:n]
    return simpson(r * (r * u.vloc[:n] + u.zval), u.rab[:n])


def vloc_of_q(u, q, volume):
    """Local pseudopotential form factor V_loc(q) (Ha) for q > 0, and the alpha-Z term for q = 0."""
    if q < 1e-12:
        return 4 * np.pi / volume * vloc_g0(u)
    return 4 * np.pi / volume * (vloc_sr(u, q) - u.zval * np.exp(-q * q / 4.0) / (q * q))


def rho_core_of_q(u, q, volume):
    if u.rho_core is None:
        return 0.0
    n = u.msh
    r = u.r[:n]
    return 4 * np.pi / volume * simpson(r * r * u.rho_core[:n] * sph_bessel(0, q * r), u.rab[:n])


def rho_atom_of_q(u, q, volume):
    n = u.msh
    return simpson(u.rho_atom[:n] * sph_bessel(0, q * u.r[:n]), u.rab[:n]) / volume


def wfc_radial(u, iw, q):
    """int r^2 chi(r) j_l(q r) dr over the msh points (without 4 pi / sqrt(Omega))."""
    n = u.msh
    r = u.r[:n]
    return simpson(r * u.rchi[iw][:n] * sph_bessel(u.wfc_l[iw], q * r), u.rab[:n])


def beta_radial(u, ib, q):
    """int r^2 beta(r) j_l(q r) dr over the kkbeta points (without 4 pi / sqrt(Omega))."""
    n = u.kkbeta
    r = u.r[:n]
    return simpson(r * u.rbeta[ib][:n] * sph_bessel(u.beta_l[ib], q * r), u.rab[:n])
