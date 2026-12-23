"""TenXC v9: opposite-spin UEG subtraction, local derivatives and grid response."""

import ctypes

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss

from loupdft._lib import check, lib, release_cached_devices


def _reference(rs, z):
    """Independent physical q, imaginary frequency and Fermi sphere quadrature.

    Integrate the occupied radial momentum *numerically*, not with the
    generator's closed Lindhard function. Differentiating the upper limits
    gives the two Fermi-surface terms without finite differences. See
    Lindhard, K. Dan. Vidensk. Selsk. Mat. Fys. Medd. 28, no. 8 (1954).
    """
    pi = np.pi
    n = 3 / (4*pi*rs**3)
    ka, kb = np.cbrt(3*pi*pi*n * np.array([1+z, 1-z]))
    edges = np.unique([0, 0.2, 0.9, 2*ka, 2*kb, 5.2, 16.0])
    t, dt = leggauss(32)
    dq = 0.5 * np.diff(edges)[:, None]
    q = (edges[:-1, None] + dq*(1+t)).reshape(-1, 1)
    wq = (dq*dt).reshape(-1, 1)
    t, dt = leggauss(64)
    angle = pi/8 * (1+t)**2
    scale = q * (max(ka, kb) + q/2)
    freq = scale * np.tan(angle)
    wf = scale * dt * (pi/4) * (1+t) / np.cos(angle)**2
    p, dp = leggauss(56)
    u = (1+p)**2/4
    du = dp * (1+p)/2

    def sphere(k):
        def integrand(r):
            denom = (q[:, :, None]*(q[:, :, None]/2-r))**2 + freq[:, :, None]**2
            return r * np.log1p(2*q[:, :, None]**3 * r / denom)

        # Cluster radial nodes on both sides of k=q/2 where the static log diverges.
        mid = np.minimum(k, q/2)[:, :, None]
        low = np.sum(integrand(mid*(1-u)) * du, axis=2) * mid[:, :, 0]
        high = np.sum(integrand(mid+(k-mid)*u) * du, axis=2) * (k-mid[:, :, 0])
        norm = 4*pi*pi*q
        return (low+high)/norm, integrand(k)[:, :, 0]/norm

    a, da = sphere(ka)
    b, db = sphere(kb)
    dr = -(ka*da/a + kb*db/b) / (2*rs)
    dz = (ka*da/(a*(1+z)) - kb*db/(b*(1-z))) / 6
    measure = q*q*wq*wf / (4*pi**3*n)

    def single(mu):
        v = 4*pi*np.exp(-q*q/(4*mu*mu)) / (q*q)
        x = 2*v*np.sqrt(a*b)
        term = measure * 0.425**2 * x**4 / (1 + 0.425*x)**3
        pull = term * (1 + 3/(1 + 0.425*x))
        return np.array([term.sum(), (3/rs)*term.sum() + np.sum(pull*dr), np.sum(pull*dz)])

    return single(2.60) - single(0.45)


def _point(ra, rb, sigma, tau, eta):
    fn = lib().ldft_test_v9_ueg
    ptr = ctypes.POINTER(ctypes.c_double)
    fn.argtypes = [ctypes.c_double]*5 + [ptr]
    fn.restype = ctypes.c_int
    out = np.empty(8)
    check(fn(ra, rb, sigma, tau, eta, out.ctypes.data_as(ptr)))
    return out


@pytest.mark.parametrize('rs,z', [(0.117, 0.), (0.63, -0.37), (1.81, 0.), (3.15, 0.81),
                                  (6.2, 0.995), (23.3, -0.62)])
def test_ueg_increment_and_spin_derivatives(rs, z):
    n = 3/(4*np.pi*rs**3)
    a, b = 0.5*n*(1+z), 0.5*n*(1-z)
    tau = 0.3*(6*np.pi**2)**(2/3)*(a**(5/3)+b**(5/3))
    v8 = _point(a, b, 0., tau, 0.)
    ref = _reference(rs, z)
    assert ref[0] > 0
    assert abs(v8[0]-ref[0]) < 3e-8
    assert abs(rs*(v8[1]-ref[1])) < 2e-6
    assert abs(v8[2]-ref[2]) < 3e-6
    for eta in (0.17, -0.23):
        v9 = _point(a, b, 0., tau, eta)
        # In a uniform gas the SR energy density must subtract *all* of
        # the added MR energy, including for a negative coupling.
        assert abs((v9[3]-v8[3])/n + eta*ref[0]) < 1e-8
        swapped = _point(b, a, 0., tau, eta)
        np.testing.assert_allclose(swapped, v9[[0, 1, 2, 3, 5, 4, 6, 7]] * [1, 1, -1, 1, 1, 1, 1, 1],
                                   atol=1e-13, rtol=2e-12)


def test_sr_increment_uks_variations_and_one_electron_limit():
    def delta(p):
        return (_point(*p, 0.2) - _point(*p, 0.))[3:]

    for p in (np.array([.073, .021, .002, .055]), np.array([.06, .06, .005, .081])):
        out = delta(p)
        for i in range(4):
            dp = np.zeros(4)
            dp[i] = p[i] * 2e-5
            fd = (delta(p+dp)[0] - delta(p-dp)[0]) / (2*dp[i])
            assert abs(out[1+i]-fd) < 2e-9
    for a, b in ((0.0, .13), (.13, 0.0)):
        tau_w = .02/(8*(a+b))
        point = _point(a, b, .02, tau_w, .2)
        assert point[0] == 0.0 and abs(point[3]) < 1e-13
        np.testing.assert_array_equal(delta([a, b, .02, tau_w]), 0.0)


def test_v9_grid_and_real_z_magnetic_derivatives():
    """Differentiate the *increment*, so a stale v8 response cannot pass."""
    from pyscf import gto
    from loupdft.tenxc_v7 import TenXCV7, _vxc_v7_rks, _vxc_v7_uks
    from loupdft.tenxc_v7_nmr import _v7_fxc_apply_sym, _v7_fxc_giao, _v7_vxc_giao

    mol = gto.M(atom='H 0 0 0; F 0.2 0 0.9', basis='def2-svp', verbose=0)
    kw = dict(x_scale=0., c_scale=1., omega_x=.35, omega_lo=.45, omega_hi=2.60, c_mr_os=1.)
    x = np.eye(mol.nao)*np.sqrt(mol.nelectron/mol.nao)
    h = 2e-5
    with TenXCV7.v9(mol, mr_eta=.17, grid_level=1, dyson_grid_level=0, for_response=True).build() as tx:
        fit = tx.fit_j
        fit.set_k_single(False)
        fit.fxc_set_ref(x)

        def evaluate(eta):
            tx.mr_eta = eta
            tx._sync_v72_xc()
            v, e, _ = _vxc_v7_rks(fit, x, **kw)
            up, down, eu, _ = _vxc_v7_uks(fit, x/np.sqrt(2), x/np.sqrt(2), **kw)
            np.testing.assert_allclose([up, down], [v, v], atol=1e-10)
            assert abs(e-eu) < 1e-10
            # Nonzero polarization exercises the 2-D device spline and d/dz,
            # rather than only the precontracted closed-shell slice.
            xa, xb = x*np.sqrt(.63), x*np.sqrt(.37)
            va, _, _, _ = _vxc_v7_uks(fit, xa, xb, **kw)
            _, _, ea_p, _ = _vxc_v7_uks(fit, np.sqrt(1+h)*xa, xb, **kw)
            _, _, ea_m, _ = _vxc_v7_uks(fit, np.sqrt(1-h)*xa, xb, **kw)
            xp, xm = np.sqrt(1+h)*x, np.sqrt(1-h)*x
            vp, ep, _ = _vxc_v7_rks(fit, xp, **kw)
            vm, em, _ = _vxc_v7_rks(fit, xm, **kw)
            gp = _v7_vxc_giao(fit, xp, **kw)
            gm = _v7_vxc_giao(fit, xm, **kw)
            dm = x @ x.T
            return ((ea_p-ea_m)/(2*h), np.sum(va*(xa @ xa.T)),
                    (ep-em)/(2*h), np.sum(v*dm), (vp-vm)/(2*h), _v7_fxc_apply_sym(fit, dm, h, **kw),
                    (gp-gm)/(2*h), _v7_fxc_giao(fit, dm, h, **kw))

        increment = [a-b for a, b in zip(evaluate(.17), evaluate(0.))]
        for fd, actual in zip(increment[::2], increment[1::2]):
            assert np.max(np.abs(fd)) > 1e-7
            np.testing.assert_allclose(actual, fd, rtol=2e-5, atol=2e-8)
    release_cached_devices()
