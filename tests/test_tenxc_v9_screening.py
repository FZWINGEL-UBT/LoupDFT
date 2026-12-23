"""TenXC v9: native screening vs independent pair-space and finite-field oracles."""

import numpy as np
import pytest
from pyscf import df, gto

from loupdft._lib import release_cached_devices
from loupdft.tenxc import imaginary_freq_quadrature
from loupdft.tenxc_v7 import TenXCV7
from loupdft.tenxc_v7_nmr import _v7_nmr_response_rks


S = 0.85 / 2
KW = dict(grid_level=2, dyson_grid_level=0, frozen_core=False, nomega=8,
          single_switch=None, coarse_grid_level=None, ozaki_slices=0, lr_compress=0.0,
          conv_tol=1e-12, conv_tol_grad=1e-10)


def _h2(z=1.5, ion=False):
    return gto.M(atom=f'H 0 0 0; H 0 0 {z}', unit='Bohr', basis='def2-svp',
                 spin=int(ion), charge=int(ion), verbose=0)


def _g(x, eta):
    return (np.log1p(S*x) - S*x) / (2*S**2) + eta*S**2*x**4 / (1 + S*x)**3


def test_concavity_and_parameter_domain():
    mol = _h2()
    # Worst curvature relative to the parent is attained at s*x=2.
    x = 2/S
    h = 2e-3
    for eta, sign in ((0.28, -1), (0.282, 1)):
        curvature = (_g(x+h, eta) - 2*_g(x, eta) + _g(x-h, eta)) / h**2
        assert sign*curvature > 1e-5
    for eta in (np.nan, np.inf, -np.inf, 9/32, -9/32, 0.282):
        with pytest.raises(ValueError, match='mr_eta'):
            TenXCV7.v9(mol, mr_eta=eta)
    for kw in (dict(mr_mode='none'), dict(mr_beta=1.), dict(omega_lo=.5),
               dict(omega_hi=3.), dict(c_mr_os=0.), dict(nomega=0), dict(sigma2=4.), dict(fxc_mode=2)):
        with pytest.raises(ValueError, match='mr_eta'):
            TenXCV7.v9(mol, mr_eta=0.1, **kw)


def _spin_reference(mol, result, eta, unrestricted):
    """Use SVD of the occupied-virtual cross-spin interaction, not auxiliary eigenvalues."""
    aux = df.make_auxmol(mol, auxbasis=df.make_auxbasis(mol, mp2fit=True))
    raw = df.incore.aux_e2(mol, aux, intor='int3c2e')
    metric = aux.intor('int2c2e')
    spins = []
    for i, no in enumerate(mol.nelec):
        c = result.mo_coeff[i] if unrestricted else result.mo_coeff
        e = result.mo_energy[i] if unrestricted else result.mo_energy
        b = np.einsum('uvP,ui,va->Pia', raw, c[:, :no], c[:, no:], optimize=True)
        spins.append((np.linalg.solve(metric, b.reshape(aux.nao, -1)),
                      (e[None, no:] - e[:no, None]).ravel()))
    (a, da), (b, db) = spins
    lo = max(1e-4, min(da.min(), db.min()))
    om, wt = imaginary_freq_quadrature(KW['nomega'], lo, max(lo+1., da.max(), db.max()))
    values = []
    for cutoff in (2.60, 0.45):
        with aux.with_range_coulomb(cutoff):
            v = a.T @ aux.intor('int2c2e') @ b
        value = 0.
        for w, weight in zip(om, wt):
            l = np.sqrt(2*da / (da**2 + w**2))
            r = np.sqrt(2*db / (db**2 + w**2))
            sigma = np.linalg.svd(l[:, None] * v * r[None, :], compute_uv=False)
            value += weight * _g(2*sigma, eta).sum() / (2*np.pi)
        values.append(value)
    return np.array(values)


@pytest.mark.parametrize('open_shell,eta', [(False, 0.21), (True, -0.13)])
def test_native_screening_vs_spin_pair_svd(open_shell, eta):
    mol = (gto.M(atom='He 0 0 0; He 0 0 1.15', charge=1, spin=1, basis='def2-svp', verbose=0)
           if open_shell else _h2())
    with TenXCV7.v9(mol, mr_eta=eta, use_thc=False, **KW) as tx:
        result = tx.kernel()
    release_cached_devices()
    assert result.converged
    hi, lo = _spin_reference(mol, result, eta, open_shell)
    np.testing.assert_allclose([result.e_c_os_hi, result.e_c_os_lo, result.e_c_mr_os],
                               [hi, lo, hi-lo], atol=2e-10, rtol=0.)
    if not open_shell:
        with TenXCV7.v9(mol, mr_eta=eta, use_thc=False, unrestricted=True, **KW) as tx:
            u = tx.kernel()
        release_cached_devices()
        assert u.e_c_mr_os == pytest.approx(result.e_c_mr_os, abs=1e-10, rel=0.)


def test_zero_eta_and_one_electron_limit():
    mol = _h2()
    with TenXCV7.v8(mol, use_thc=False, **KW) as tx:
        baseline = tx.kernel()
    with TenXCV7.v9(mol, mr_eta=0., use_thc=False, **KW) as tx:
        zero = tx.kernel()
    with TenXCV7.v9(_h2(ion=True), mr_eta=.2, use_thc=False, **KW) as tx:
        ion = tx.kernel()
    release_cached_devices()
    np.testing.assert_allclose([zero.e_tot, zero.e_c_mr_os],
                               [baseline.e_tot, baseline.e_c_mr_os], atol=1e-11, rtol=0.)
    assert ion.e_c_mr_os == 0.


def test_dense_log_rpa_high_frequency_rank_one():
    """One transition gives a dense rank-one X with a nonzero, sub-epsilon energy."""
    mol = gto.M(atom='H 0 0 0; F 0 0 1.8', unit='Bohr', basis='def2-svp', verbose=0)
    w = 2.**16
    with TenXCV7.v8(mol, auxbasis='def2-universal-jkfit', use_thc=False, for_response=True, **KW).build() as tx:
        fit, aux = tx.fit_j, tx.auxmol_j
        n = fit.naux
        assert n >= 64
        transform = fit._wfit
        if transform is None:
            transform = np.linalg.inv(np.linalg.cholesky(aux.intor('int2c2e')))
        k = np.arange(1, n+1)
        b, u = np.sin(k) / np.sqrt(n), np.cos(k) / np.sqrt(n)
        bu = transform.T @ np.column_stack((b, u))
        alpha = 4 / (1 + w*w)
        ref = []
        for cutoff in (2.60, .45):
            # Two-vector Gram matrix, independent of the auxiliary eigensystem.
            with aux.with_range_coulomb(cutoff):
                gram = bu.T @ aux.intor('int2c2e') @ bu
            mu = alpha * gram[0, 0]
            # log1p(S*mu) - S*mu through cubic order; omitted relative error O(mu^2).
            energy = mu**2 * (-.25 + S*mu/6)
            # Directional curvature at t=0 for b + i*t*u: rank-one resolvent,
            # with both Pi'' and the skew Pi' squared contribution.
            curvature = alpha**2 * (w*w*np.linalg.det(gram) - gram[0, 1]**2) / (1 + S*mu)
            ref.append((energy, curvature))

        eye = np.eye(mol.nao)
        b1 = np.zeros((3, n, 1, 1))
        b1[0, :, 0, 0] = u
        out = _v7_nmr_response_rks(
            fit, eye[:, :1], 0, eye[:, 1:2], np.zeros(1), np.ones(1), b[:, None, None],
            b1, np.zeros((3, 1, 1)), np.zeros((3, 1, 1)), None, np.array([w]), np.array([2*np.pi]),
            c_mr_os=1., sigma2=2*S, mr_mode_int=4, mr_eta=0., include_dyson=False,
            return_freq_derivs=True,
        )
    release_cached_devices()
    gam1, energies, ew, _ = out[5:]
    energy, curvature = np.subtract(*ref)
    assert energy < 0. and curvature > 0.
    np.testing.assert_allclose([energies[1], ew[0], 2*(gam1[0, :, 0, 0] @ u)],
                               [energy, energy, curvature], rtol=2e-8, atol=0.)


def test_dense_response_across_zero_rank_node(monkeypatch):
    """The staged Pi and Y must not leak between a finite node, a zero pivot and the next finite node."""
    monkeypatch.setenv("LOUPDFT_NMR_UK_THR", "0")
    mol = gto.M(atom='P 0 0 0; P 0 2 2; P 2 0 2; P 2 2 0', basis='def2-svp', verbose=0)
    with TenXCV7.v8(mol, auxbasis='def2-universal-jkfit', use_thc=False, for_response=True, **KW).build() as tx:
        n, no, nv = tx.fit_j.naux, 8, 36
        eye = np.eye(mol.nao)
        b = .2 * np.eye(n, no*nv).reshape(n, no, nv)
        b1 = np.random.default_rng(413).normal(scale=.01, size=(3, n, no, nv))
        freq = np.array([.3, 1., 2.**30, 2.])
        weights = np.array([.1, .2, .5, .3])

        def response(nodes):
            return _v7_nmr_response_rks(
                tx.fit_j, eye[:, :no], 0, eye[:, no:no+nv], np.zeros(no), np.linspace(.7, 2., nv),
                b, b1, np.zeros((3, no, no)), np.zeros((3, nv, nv)), np.array([[.2, .1, .4, .3]]),
                freq[nodes], weights[nodes], sigma2=2*S, mr_mode_int=4, return_mv=True, return_mk=True,
                return_freq_derivs=True,
            )

        combined = response(slice(None))
        separate = [response([j]) for j in range(len(freq))]
    release_cached_devices()
    for actual, terms in zip(combined[:-2], zip(*separate)):
        np.testing.assert_allclose(actual, sum(terms), rtol=2e-10, atol=2e-12)
    for k in (-2, -1):
        np.testing.assert_allclose(combined[k], np.concatenate([r[k] for r in separate]), rtol=2e-10, atol=2e-12)


def test_degenerate_screened_response_and_complex_finite_field():
    """Hold gaps equal and whiten two transitions so the high-cutoff modes coincide."""
    mol = _h2()
    eta, c, w, wt = .23, .71, .8, 1.7
    with TenXCV7.v9(mol, mr_eta=eta, use_thc=False, for_response=True, **KW).build() as tx:
        fit, aux = tx.fit_j, tx.auxmol_j
        transform = fit._wfit
        if transform is None:
            transform = np.linalg.inv(np.linalg.cholesky(aux.intor('int2c2e')))

        def potential(cutoff):
            with aux.with_range_coulomb(cutoff):
                return transform @ aux.intor('int2c2e') @ transform.T

        hi, lo = potential(2.60), potential(.45)
        eig, u = np.linalg.eigh(hi)
        b = u[:, -2:] / np.sqrt(eig[-2:])
        b *= np.sqrt((1 + w*w) / (2*S))
        # Both imaginary perturbations have a noncommuting (antisymmetric) Pi response.
        db = b @ np.array([[.2, .5], [-.3, .1]])
        dm = b @ np.array([[.4, -.1], [.6, -.2]])
        b1 = np.stack((db, dm, np.zeros_like(b)))[:, :, None, :]
        eye = np.eye(mol.nao)
        out = _v7_nmr_response_rks(
            fit, eye[:, :1], 0, eye[:, 1:3], np.zeros(1), np.ones(2), b[:, None, :],
            b1, np.zeros((3, 1, 1)), np.zeros((3, 2, 2)), None, np.array([w]), np.array([wt]),
            c_mr_os=c, sigma2=2*S, mr_mode_int=4, mr_eta=eta, include_dyson=False,
            return_mv=True, return_freq_derivs=True,
        )
    release_cached_devices()
    _, pvv, gam, p1o, p1v, gam1, mlo, mhi, energies, ew, dew = out
    for response in (p1o, p1v, gam1):
        np.testing.assert_array_equal(response[2], 0.)

    def energy(bmat=b, freq=w, vhi=hi, vlo=lo, gap=1.):
        # At finite imaginary perturbation Pi is real, not symmetric. Use the full
        # matrix resolvent, never a Hermitian eigensolver or a scalar derivative.
        pi = 4 * np.real((bmat / (gap + 1j*freq)) @ bmat.conj().T)
        value = 0.
        for sign, v in ((1, vhi), (-1, vlo)):
            x = pi @ v
            a = np.eye(len(x)) + S*x
            y = np.linalg.solve(a, x)
            value += sign * ((np.linalg.slogdet(a)[1] - S*np.trace(x)) / (2*S**2)
                             + eta*S**2*np.trace(x @ y @ y @ y))
        return c * wt * value / (2*np.pi)

    def fd(f, h=1e-5):
        return (f(h) - f(-h)) / (2*h)

    pref = wt/(2*np.pi)
    np.testing.assert_allclose([c*energies[1], pref*ew[0]], energy(), atol=1e-11, rtol=0.)
    actual = [2*np.sum(gam[:, 0]*db), np.trace(pvv), np.sum(mhi*hi), np.sum(mlo*lo), pref*dew[0]]
    expected = [fd(lambda h: energy(b+h*db)), fd(lambda h: energy(gap=1+h)),
                fd(lambda h: energy(vhi=(1+h)*hi)), fd(lambda h: energy(vlo=(1+h)*lo)),
                fd(lambda h: energy(freq=w+h))]
    np.testing.assert_allclose(actual, expected, atol=2e-8, rtol=0.)
    ff = fd(lambda h: fd(lambda k: energy(b + 1j*(h*db+k*dm)), 2e-4), 2e-4)
    np.testing.assert_allclose([2*np.sum(gam1[0, :, 0]*dm), 2*np.sum(gam1[1, :, 0]*db)],
                               ff, atol=2e-7, rtol=0.)


@pytest.mark.parametrize('thc', [False, True])
@pytest.mark.parametrize('eta', [0., .2])
def test_screened_nuclear_gradient(thc, eta):
    # H2 sits on tau = tau_W. The relaxed-density response samples both sides.
    def evaluate(z, grad=False):
        with TenXCV7.v9(_h2(z), mr_eta=eta, use_thc=thc, **KW) as tx:
            result = tx.kernel()
            assert result.converged
            if grad:
                return tx.nuc_grad(correlated=True, use_thc=thc, ralda_mode=2, tol=1e-11)[1, 2]
            return result.e_tot

    z, h = 1.5, 1e-4
    analytic = evaluate(z, grad=True)
    fd = (evaluate(z+h) - evaluate(z-h)) / (2*h)
    release_cached_devices()
    assert analytic == pytest.approx(fd, abs=5e-7, rel=0.)
