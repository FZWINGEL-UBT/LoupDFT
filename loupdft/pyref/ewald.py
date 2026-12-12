"""Ewald sum of point charges in a neutralising background (reference side, NumPy)."""

from __future__ import annotations

import itertools

import numpy as np
from scipy.special import erf, erfc, erfcx

from .basis import reciprocal


def ewald_energy(cell, frac, z, eta=None, xmax=7.5):
    """Energy in Hartree. `eta` is the splitting parameter (any positive value gives the same result)."""
    cell = np.asarray(cell, float)
    frac = np.asarray(frac, float)
    z = np.asarray(z, float)
    vol = abs(np.linalg.det(cell))
    B = reciprocal(cell)
    n = len(z)
    if eta is None:
        eta = 1.7 / vol ** (2.0 / 3.0)  # deliberately different from the engine's choice
    seta = np.sqrt(eta)
    rcut, gcut = xmax / seta, 2 * seta * xmax
    nr = [int(np.ceil(rcut * np.linalg.norm(B[i]) / (2 * np.pi))) + 1 for i in range(3)]
    ng = [int(np.ceil(gcut * np.linalg.norm(cell[i]) / (2 * np.pi))) for i in range(3)]
    df = frac[:, None, :] - frac[None, :, :]
    df -= np.round(df)
    d0 = df @ cell
    e_real = 0.0
    for i in itertools.product(*[range(-k, k + 1) for k in nr]):
        d = np.linalg.norm(d0 + np.array(i) @ cell, axis=2)
        mask = (d > 1e-12) & (d <= rcut)
        zz = np.outer(z, z)
        e_real += 0.5 * np.sum(zz[mask] * erfc(seta * d[mask]) / d[mask])
    m = np.array(list(itertools.product(*[range(-k, k + 1) for k in ng])))
    m = m[np.any(m != 0, axis=1)]
    g = m @ B
    g2 = (g * g).sum(1)
    keep = g2 <= gcut * gcut
    g, g2 = g[keep], g2[keep]
    s = (z[None, :] * np.exp(1j * g @ (frac @ cell).T)).sum(1)
    e_rec = 2 * np.pi / vol * np.sum(np.exp(-g2 / (4 * eta)) / g2 * np.abs(s) ** 2)
    return e_real + e_rec - seta / np.sqrt(np.pi) * np.sum(z * z) - np.pi * z.sum() ** 2 / (2 * vol * eta)


def strained(cell, eps):
    """Cell after the homogeneous strain r -> (1 + eps) r (rows of `cell` are lattice vectors)."""
    return np.asarray(cell) @ (np.eye(3) + np.asarray(eps)).T


def _parry_psi(gp: float, zv: np.ndarray, alpha: float, sa: float) -> np.ndarray:
    """Overflow-safe evaluator of exp(gp * zv) * erfc(gp / (2 sqrt(alpha)) + sqrt(alpha) * zv).

    Uses erfcx(x) = exp(x^2) erfc(x) on non-negative arguments only so neither exp(gp * zv) nor
    erfcx ever overflows for any gp * |zv|.
    """
    u = gp / (2.0 * sa) + sa * zv
    gauss = np.exp(-gp * gp / (4.0 * alpha) - alpha * zv * zv)
    pos = u >= 0.0
    u_pos = np.where(pos, u, 0.0)
    u_neg = np.where(pos, 0.0, -u)
    arg_exp = np.where(pos, 0.0, gp * zv)
    return np.where(pos, gauss * erfcx(u_pos), 2.0 * np.exp(arg_exp) - gauss * erfcx(u_neg))


def ewald_2d(cell, frac, z, eta=None, xmax=7.5):
    """2D-periodic Ewald energy, forces, and stress in Hartree a.u. (reference side, NumPy).

    Implements the overflow-safe Parry 2D analytic Ewald sum with the exact QE ``assume_isolated='2D'``
    G=0 shift ``+pi * L_z * Q^2 / (4 * A)`` (and ``diag(+1, +1, -1) * pi * Q^2 / (4 * A^2)`` on stress):
      - D. E. Parry, Surf. Sci. 49, 433 (1975); Surf. Sci. 54, 195 (1976).
      - T. Sohier, M. Calandra & F. Mauri, Phys. Rev. B 96, 075448 (2017).

    Returns ``(energy, forces, stress)`` in Ha, Ha/Bohr ``(nat, 3)``, and Ha/Bohr^3 ``(3, 3)`` with
    the convention ``sigma = -(1 / Omega) dE / d eps``.
    """
    cell = np.asarray(cell, float)
    frac = np.asarray(frac, float)
    z = np.asarray(z, float)
    a0, a1, a2 = cell[0], cell[1], cell[2]
    if (abs(a0[2]) > 1e-8 * np.linalg.norm(a0)
            or abs(a1[2]) > 1e-8 * np.linalg.norm(a1)
            or abs(a2[0]) > 1e-8 * np.linalg.norm(a2)
            or abs(a2[1]) > 1e-8 * np.linalg.norm(a2)
            or a2[2] <= 0.0):
        raise ValueError("ewald_2d requires a0, a1 in the xy plane and a2 = (0, 0, L_z) with L_z > 0")

    n = len(z)
    if n == 0:
        return 0.0, np.zeros((0, 3), float), np.zeros((3, 3), float)

    area = abs(a0[0] * a1[1] - a0[1] * a1[0])
    lz_full = float(a2[2])
    vol = area * lz_full
    B = reciprocal(cell)

    if eta is None:
        # Deliberately distinct from the C++ engine's pi * sqrt(N) / A for independent G1 eta-invariance checks.
        eta = 1.3 * np.pi * np.sqrt(float(n)) / area
    alpha = float(eta)
    if alpha <= 0.0:
        raise ValueError("eta must be positive")
    sa = np.sqrt(alpha)
    rcut, gcut = xmax / sa, 2.0 * sa * xmax
    nr = [int(np.ceil(rcut * np.linalg.norm(B[i]) / (2.0 * np.pi))) + 1 for i in range(2)]
    ng = [int(np.ceil(gcut * np.linalg.norm(cell[i]) / (2.0 * np.pi))) for i in range(2)]

    # Minimum-image displacements: in-plane wrapped into [-0.5, 0.5) and z_ij wrapped into (-L_z/2, L_z/2).
    df = frac[:, None, :] - frac[None, :, :]
    df -= np.round(df)
    d0 = df @ cell
    zij = d0[:, :, 2]
    zz = np.outer(z, z)

    # 1. Real-space 2D sum (n_z = 0 strictly).
    e_real = 0.0
    forces = np.zeros((n, 3), float)
    stress = np.zeros((3, 3), float)
    c_spi = 2.0 * sa / np.sqrt(np.pi)
    for i0, i1 in itertools.product(range(-nr[0], nr[0] + 1), range(-nr[1], nr[1] + 1)):
        vec = d0 + i0 * a0 + i1 * a1
        r2 = (vec * vec).sum(axis=2)
        r = np.sqrt(r2)
        mask = (r > 1e-12) & (r <= rcut)
        if not np.any(mask):
            continue
        rm = r[mask]
        er = erfc(sa * rm)
        ex = np.exp(-alpha * rm * rm)
        e_real += 0.5 * float(np.sum(zz[mask] * er / rm))
        g = np.zeros_like(r)
        g[mask] = zz[mask] * (er / (rm ** 3) + c_spi * ex / (rm * rm))
        forces += np.einsum("ij,ija->ia", g, vec)
        stress += (0.5 / vol) * np.einsum("ij,ija,ijb->ab", g, vec, vec)

    # 2. Self-interaction term.
    e_self = -sa / np.sqrt(np.pi) * float(np.sum(z * z))

    # 3. G_par = 0 term: -(pi/A) sum_{ij} Z_i Z_j [z_ij erf(sqrt(a) z_ij) + exp(-a z_ij^2)/sqrt(pi a)].
    erf_z = erf(sa * zij)
    exp_z = np.exp(-alpha * zij * zij)
    h = zij * erf_z + exp_z / (np.sqrt(np.pi) * sa)
    e_g0 = -(np.pi / area) * float(np.sum(zz * h))
    forces[:, 2] += (2.0 * np.pi / area) * (zz * erf_z).sum(axis=1)
    stress[0, 0] += e_g0 / vol
    stress[1, 1] += e_g0 / vol
    stress[2, 2] += (np.pi / (vol * area)) * float(np.sum(zz * zij * erf_z))

    # 4. G_par != 0 term using half-disk inversion symmetry (factor of 2).
    m_half = [
        (m0, m1)
        for m0 in range(0, ng[0] + 1)
        for m1 in range(-ng[1], ng[1] + 1)
        if m0 > 0 or m1 > 0
    ]
    e_g = 0.0
    s_g_inplane = np.zeros((2, 2), float)
    s_g_zz = 0.0
    s_g_xz = np.zeros(2, float)
    if m_half:
        m_arr = np.array(m_half, float)
        G = m_arr @ B[:2, :2]
        gp2 = (G * G).sum(axis=1)
        keep = gp2 <= gcut * gcut
        G, gp2 = G[keep], gp2[keep]
        gp_arr = np.sqrt(gp2)
        rpar = d0[:, :, :2]
        inv_sqrt_pi_a = 1.0 / (np.sqrt(np.pi) * sa)
        for gvec, gp in zip(G, gp_arr):
            th = rpar[:, :, 0] * gvec[0] + rpar[:, :, 1] * gvec[1]
            cth, sth = np.cos(th), np.sin(th)
            pp = _parry_psi(gp, zij, alpha, sa)
            pm = _parry_psi(gp, -zij, alpha, sa)
            F = pp + pm
            diff = pp - pm
            gauss = np.exp(-gp * gp / (4.0 * alpha) - alpha * zij * zij)
            dF_dG = zij * diff - 2.0 * inv_sqrt_pi_a * gauss
            w = zz * cth
            # Factor of 2 for half-disk (+/- G_par) symmetry.
            e_g += (np.pi / area) * float(np.sum(w * F)) / gp
            forces[:, :2] += (2.0 * np.pi / area) * np.outer((zz * sth * F).sum(axis=1), gvec / gp)
            forces[:, 2] -= (2.0 * np.pi / area) * (w * diff).sum(axis=1)
            coeff = (np.pi / (area * vol)) * float(np.sum(w * (gp * dF_dG - F))) / (gp ** 3)
            s_g_inplane += coeff * np.outer(gvec, gvec)
            s_g_zz -= (np.pi / (area * vol)) * float(np.sum(w * zij * diff))
            s_g_xz += (np.pi / (area * vol)) * float(np.sum(zz * sth * F * zij)) * (gvec / gp)

    stress[0, 0] += e_g / vol + s_g_inplane[0, 0]
    stress[0, 1] += s_g_inplane[0, 1]
    stress[1, 0] += s_g_inplane[1, 0]
    stress[1, 1] += e_g / vol + s_g_inplane[1, 1]
    stress[2, 2] += s_g_zz
    stress[0, 2] += s_g_xz[0]
    stress[2, 0] += s_g_xz[0]
    stress[1, 2] += s_g_xz[1]
    stress[2, 1] += s_g_xz[1]

    # 5. Exact QE assume_isolated='2D' G=0 shift.
    q_tot = float(np.sum(z))
    e_shift = np.pi * lz_full * q_tot * q_tot / (4.0 * area)
    s_shift = np.pi * q_tot * q_tot / (4.0 * area * area)
    stress[0, 0] += s_shift
    stress[1, 1] += s_shift
    stress[2, 2] -= s_shift

    energy = float(e_real + e_self + e_g0 + e_g + e_shift)
    return energy, forces, stress


def ewald_2d_energy(cell, frac, z, eta=None, xmax=7.5):
    """2D-periodic Ewald energy in Hartree (see `ewald_2d`)."""
    energy, _, _ = ewald_2d(cell, frac, z, eta=eta, xmax=xmax)
    return energy
