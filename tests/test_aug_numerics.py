"""Numerics behind augmentation charges: real harmonics and Bessel functions up to l = 6 and the Gaunt
coefficients of the real harmonics, against SciPy."""

import numpy as np
from scipy import special

from loupdft import hooks
from loupdft.pyref import basis as rb


def test_real_harmonics_and_bessel_functions_up_to_l6_match_scipy():
    rng = np.random.default_rng(71)
    n = 4000
    v = rng.standard_normal((n, 3)) * 10.0 ** rng.uniform(-3, 2, (n, 1))
    v[:50, :2] = 0.0   # on the z axis
    v[50:100, 2] = 0.0  # in the plane
    x = np.concatenate([10.0 ** rng.uniform(-8, 2.5, n - 3), [0.0, 4.0, 7.0]])
    ylm, jl = hooks.special6(v, x)
    for l in range(7):
        ref = rb.real_ylm(l, v)
        assert np.abs(ylm[:, l * l:(l + 1) ** 2] - ref).max() < 1e-12, l
        jref = special.spherical_jn(l, x)
        scale = np.maximum(np.abs(jref), 1e-300)
        assert np.max(np.abs(jl[:, l] - jref) / np.maximum(scale, 1e-12 * np.abs(special.spherical_jn(l, x)).max())) < 1e-9, l
    # the new harmonics continue the solid harmonics of the projectors
    unit = v[100:] / np.linalg.norm(v[100:], axis=1)[:, None]
    solid = hooks.special(unit, x[100:])[0]
    assert np.abs(solid - ylm[100:, :16]).max() < 1e-13
    # the zero vector counts as the z direction
    y0 = hooks.special6(np.zeros((1, 3)), np.zeros(1))[0][0]
    assert np.abs(y0 - hooks.special6(np.array([[0.0, 0.0, 1.0]]), np.zeros(1))[0][0]).max() == 0.0


def test_gaunt_coefficients_match_a_quadrature_of_the_harmonics():
    lmax = 3
    g = hooks.gaunt(lmax)
    assert g.shape == (49, 16, 16)
    # Gauss-Legendre x uniform quadrature, exact for these polynomials
    x, w = np.polynomial.legendre.leggauss(24)
    phi = 2 * np.pi * np.arange(48) / 48
    ct, ph = np.meshgrid(x, phi, indexing="ij")
    st = np.sqrt(1 - ct ** 2)
    pts = np.stack([st * np.cos(ph), st * np.sin(ph), ct], axis=-1).reshape(-1, 3)
    wts = (w[:, None] * np.full(48, 2 * np.pi / 48)[None, :]).ravel()
    y = np.concatenate([rb.real_ylm(l, pts) for l in range(7)], axis=1)
    ref = np.einsum("p,pL,pa,pb->Lab", wts, y, y[:, :16], y[:, :16])
    assert np.abs(g - ref).max() < 1e-13
    # symmetry in the two factors, and the product rule Y_a Y_b = sum_L c Y_L at random directions
    assert np.abs(g - g.transpose(0, 2, 1)).max() == 0.0
    rng = np.random.default_rng(73)
    v = rng.standard_normal((200, 3))
    yv = np.concatenate([rb.real_ylm(l, v) for l in range(7)], axis=1)
    prod = yv[:, :16, None] * yv[:, None, :16]
    assert np.abs(prod - np.einsum("Lab,pL->pab", g, yv)).max() < 1e-12
    # selection rules: L between |l1 - l2| and l1 + l2 with the parity of l1 + l2
    for l1 in range(4):
        for l2 in range(4):
            for L in range(7):
                blk = g[L * L:(L + 1) ** 2, l1 * l1:(l1 + 1) ** 2, l2 * l2:(l2 + 1) ** 2]
                allowed = abs(l1 - l2) <= L <= l1 + l2 and (L + l1 + l2) % 2 == 0
                assert allowed or np.all(blk == 0.0), (L, l1, l2)
