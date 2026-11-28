"""Ewald sum of point charges in a neutralising background (reference side, NumPy)."""

from __future__ import annotations

import itertools

import numpy as np
from scipy.special import erfc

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
