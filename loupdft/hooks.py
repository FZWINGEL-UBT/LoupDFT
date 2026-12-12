"""Python wrappers of the operator-level test hooks (``ldft_test_*``)."""

from __future__ import annotations

import ctypes

import numpy as np

from ._lib import check, lib, ptr


def fft3d(x: np.ndarray, direction: int) -> np.ndarray:
    """Batched dense 3D FFT of ``x[batch, n1, n2, n3]`` (complex128 or complex64), unnormalised."""
    assert x.ndim == 4 and x.dtype in (np.complex128, np.complex64)
    x = np.ascontiguousarray(x)
    out = np.empty_like(x)
    b, n1, n2, n3 = x.shape
    check(lib().ldft_test_fft3d(n1, n2, n3, b, direction, int(x.dtype == np.complex64), ptr(x), ptr(out)))
    return out


def orthonormalize(x: np.ndarray, real: bool = False, single: bool = False):
    """The orthonormalisation ladder on ``x[nks, nb, npw]`` (complex128): (orthonormal columns, tier used)."""
    assert x.ndim == 3
    x = np.ascontiguousarray(x, dtype=np.complex128)
    out = np.empty_like(x)
    nks, nb, npw = x.shape
    tier = ctypes.c_int()
    check(lib().ldft_test_orthonormalize(npw, nb, nks, int(real), int(single), ptr(x), ptr(out), ctypes.byref(tier)))
    return out, tier.value


def reduce_dot(x: np.ndarray, y: np.ndarray) -> float:
    x = np.ascontiguousarray(x, dtype=np.float64)
    y = np.ascontiguousarray(y, dtype=np.float64)
    res = ctypes.c_double()
    check(lib().ldft_test_reduce_dot(ctypes.c_int64(x.size), ptr(x), ptr(y), ctypes.byref(res)))
    return res.value


def special(xyz: np.ndarray, x: np.ndarray):
    """Device solid harmonics (n, 16), their gradients (n, 16, 3) and spherical Bessel functions (n, 4)."""
    xyz = np.ascontiguousarray(xyz, dtype=np.float64).reshape(-1, 3)
    x = np.ascontiguousarray(x, dtype=np.float64)
    n = len(x)
    assert len(xyz) == n
    ylm = np.empty((n, 16))
    dylm = np.empty((n, 16, 3))
    jl = np.empty((n, 4))
    check(lib().ldft_test_special(ctypes.c_int64(n), ptr(xyz), ptr(x), ptr(ylm), ptr(dylm), ptr(jl)))
    return ylm, dylm, jl


def special6(xyz: np.ndarray, x: np.ndarray):
    """Device real spherical harmonics (n, 49) for l <= 6 and spherical Bessel functions (n, 7)."""
    xyz = np.ascontiguousarray(xyz, dtype=np.float64).reshape(-1, 3)
    x = np.ascontiguousarray(x, dtype=np.float64)
    n = len(x)
    assert len(xyz) == n
    ylm = np.empty((n, 49))
    jl = np.empty((n, 7))
    check(lib().ldft_test_special6(ctypes.c_int64(n), ptr(xyz), ptr(x), ptr(ylm), ptr(jl)))
    return ylm, jl


def gaunt(lmax: int) -> np.ndarray:
    """Gaunt coefficients of the real harmonics: [(2 lmax + 1)^2, (lmax + 1)^2, (lmax + 1)^2]."""
    out = np.empty(((2 * lmax + 1) ** 2, (lmax + 1) ** 2, (lmax + 1) ** 2))
    check(lib().ldft_test_gaunt(int(lmax), ptr(out)))
    return out


def occupations(eps, kweight, nelec: float, smearing: str, width: float, nspin: int = 1):
    """The engine's occupations and Fermi level: eps[nspin * nk, nband] -> (occ, fermi)."""
    eps = np.ascontiguousarray(eps, dtype=np.float64)
    kweight = np.ascontiguousarray(kweight, dtype=np.float64)
    nk, nband = len(kweight), eps.shape[-1]
    assert eps.size == nspin * nk * nband
    occ = np.empty_like(eps)
    fermi = ctypes.c_double()
    check(lib().ldft_test_occupations(nk, nband, nspin, ptr(eps), ptr(kweight), ctypes.c_double(nelec),
                                      smearing.encode(), ctypes.c_double(width), ptr(occ), ctypes.byref(fermi)))
    return occ, fermi.value


def table_eval(system, species: int, kind: str, q: np.ndarray, ibeta: int = 0):
    """Device interpolation of a radial table of `system` at q; returns (values, d/dq)."""
    q = np.ascontiguousarray(q, dtype=np.float64)
    val = np.empty_like(q)
    der = np.empty_like(q)
    check(lib().ldft_test_table_eval(system._h, species, kind.encode(), ibeta, ctypes.c_int64(q.size), ptr(q),
                                     ptr(val), ptr(der)))
    return val, der


def ewald(cell, frac, z, eta_scale: float = 1.0):
    """Engine Ewald sum: (energy, forces (n, 3), stress (3, 3)) in Hartree units."""
    cell = np.ascontiguousarray(cell, dtype=np.float64).reshape(3, 3)
    frac = np.ascontiguousarray(frac, dtype=np.float64).reshape(-1, 3)
    z = np.ascontiguousarray(z, dtype=np.float64)
    e = ctypes.c_double()
    f = np.empty_like(frac)
    s = np.empty((3, 3))
    check(lib().ldft_test_ewald(ptr(cell), len(z), ptr(frac), ptr(z), ctypes.c_double(eta_scale), ctypes.byref(e),
                                ptr(f), ptr(s)))
    return e.value, f, s


def ewald_2d(cell, frac, z, eta_scale: float = 1.0):
    """Engine 2D-truncated Ewald sum (Parry 1975 + QE G=0 shift, Sohier et al. PRB 96, 075448 (2017)).

    Args:
        cell: ``(3, 3)`` lattice vectors as rows in Bohr (``a3`` orthogonal to ``a1``, ``a2`` along ``+z``).
        frac: ``(natoms, 3)`` fractional atomic coordinates.
        z: ``(natoms,)`` ionic valence charges.
        eta_scale: Positive multiplier for the default 2D Ewald splitting parameter.

    Returns:
        Tuple ``(energy, forces, stress)`` in Hartree atomic units: scalar energy (Ha),
        ``forces`` of shape ``(natoms, 3)`` (Ha/Bohr), and ``stress`` of shape ``(3, 3)``
        (Ha/Bohr^3, ``sigma = -(1/Omega) dE/deps``).
    """
    cell = np.ascontiguousarray(cell, dtype=np.float64).reshape(3, 3)
    frac = np.ascontiguousarray(frac, dtype=np.float64).reshape(-1, 3)
    z = np.ascontiguousarray(z, dtype=np.float64).reshape(-1)
    if len(frac) != len(z):
        raise ValueError(f"{len(frac)} positions for {len(z)} charges")
    e = ctypes.c_double()
    f = np.empty_like(frac)
    s = np.empty((3, 3), dtype=np.float64)
    check(lib().ldft_test_ewald_2d(ptr(cell), len(z), ptr(frac), ptr(z), ctypes.c_double(eta_scale), ctypes.byref(e),
                                   ptr(f), ptr(s)))
    return e.value, f, s


def xc_points(functional: int, ra, rb, saa, sab, sbb) -> np.ndarray:
    """Device XC kernel at points; returns (n, 6): e, vra, vrb, vsaa, vsab, vsbb."""
    inp = np.ascontiguousarray(np.stack([ra, rb, saa, sab, sbb], axis=1), dtype=np.float64)
    out = np.empty((len(inp), 6))
    check(lib().ldft_test_xc_points(functional, ctypes.c_int64(len(inp)), ptr(inp), ptr(out)))
    return out


def xc_points_unpolarised(functional: int, rho, sigma, tau, alpha_reg: bool = False) -> np.ndarray:
    """The unpolarised point kernel: (e, vra, vrb, vsaa, vsab, vsbb, vta, vtb) per point, from the total
    density, sigma = |grad rho|^2 and tau."""
    inp = np.ascontiguousarray(np.stack([rho, sigma, tau], axis=1), dtype=np.float64)
    out = np.empty((len(inp), 8))
    check(lib().ldft_test_xc_points_unpolarised(functional, ctypes.c_int64(len(inp)), ptr(inp), ptr(out),
                                                int(alpha_reg)))
    return out


def xc_points_tau(functional: int, ra, rb, saa, sab, sbb, ta, tb, alpha_reg: bool = False) -> np.ndarray:
    """Device meta-GGA kernel at points; returns (n, 8): e, vra, vrb, vsaa, vsab, vsbb, vta, vtb."""
    inp = np.ascontiguousarray(np.stack([ra, rb, saa, sab, sbb, ta, tb], axis=1), dtype=np.float64)
    out = np.empty((len(inp), 8))
    check(lib().ldft_test_xc_points_tau(functional, ctypes.c_int64(len(inp)), ptr(inp), ptr(out), int(alpha_reg)))
    return out
