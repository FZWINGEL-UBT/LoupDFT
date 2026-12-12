"""Frozen periodic r²SCAN base: independent SR grid integral and energy bookkeeping."""

import numpy as np
import pytest

from loupdft._lib import LoupDFTError
from loupdft.pyref import basis as rb
from loupdft.pyref import fields as rf
from loupdft.system import System

import util


def _correlation_factor(rho):
    # TenXC's LR fit, evaluated as a polynomial rather than the native dual derivatives.
    coeff = np.array([[6.5668003, -32.53637759, 94.08687558, -93.33952213],
                      [-15.8538077, 127.26202136, -446.85243218, 472.26532141],
                      [20.51695864, -203.46655753, 753.14464137, -805.78327716],
                      [-12.16967857, 115.19047874, -424.19881184, 450.15035328]])
    r = np.cbrt(3 / (4 * np.pi * rho))
    y = .42 / np.cbrt(3 * np.pi**2 * rho)
    u = np.sqrt(r) / (1 + np.sqrt(r))
    g = 1 / (1 + np.exp(-np.polynomial.polynomial.polyval2d(u, y / (1 + y), coeff)) / y**2)
    # Perdew & Wang, PRB 45, 13244 (1992), Table I: unpolarised gas, QMC and RPA.
    q = .0621814 * (7.5957 * np.sqrt(r) + 3.5876 * r + 1.6382 * r**1.5 + .49294 * r**2)
    pw = -.0621814 * (1 + .21370 * r) * np.log1p(1 / q)
    q = .062182 * (5.1486 * np.sqrt(r) + 1.6483 * r + .23647 * r**1.5 + .20614 * r**1.75)
    rpa = -.062182 * (1 + .082477 * r) * np.log1p(1 / q)
    return 1 - g * rpa / pw


def _sr_reference(s, rho, tau, libxc):
    # NumPy FFTs on the SCF density sphere (not the wavefunction sphere).
    m = s.array('rho_miller', np.int32, (s.ng, 3))
    reciprocal = m @ rb.reciprocal(s.cell)
    fg = rf.from_grid(rho, m, s.fft_dims)
    grad = np.array([rf.to_grid(m, 1j * g * fg, s.fft_dims).real for g in reciprocal.T])
    assert rho.min() > 0  # bulk Si, no vacuum or tail thresholds in this comparison
    tau_w = (grad**2).sum(axis=0) / (8 * rho)
    gga = np.vstack((rho, grad))
    mgga = np.vstack((gga, np.zeros_like(rho), np.maximum(tau, tau_w)))
    # Libxc per electron. HJS exchange (JCP 128, 194105 (2008)) at effectively zero
    # range parameter in the denominator: exactly zero may select the library default.
    hjs = libxc.eval_xc('GGA_X_HJS_PBE', gga, omega=.42, deriv=0)[0]
    hjs0 = libxc.eval_xc('GGA_X_HJS_PBE', gga, omega=1.e-14, deriv=0)[0]
    x = libxc.eval_xc('MGGA_X_R2SCAN', mgga, deriv=0)[0] * hjs / hjs0
    c = libxc.eval_xc('MGGA_C_R2SCAN', mgga, deriv=0)[0] * _correlation_factor(rho)
    return abs(np.linalg.det(s.cell)) / s.nfft * (np.array([x, c]) @ rho)


@pytest.mark.parametrize('mesh,real,dual', [((1, 1, 1), 1, 1), ((2, 1, 1), 0, 0)])
def test_frozen_base_on_final_density(mesh, real, dual):
    libxc = pytest.importorskip('pyscf.dft.libxc')
    with System(**util.silicon(displace=.02), ecut=10., ecut_rho=80. if dual else 40.,
                kmesh=mesh, symmetry=False, real_gamma=real, dual_grid=dual, nbands=8,
                xc='r2scan', precision='double', eigensolver='lobpcg') as s:
        scf = s.scf(scf_etol=1.e-11, scf_rtol=1.e-9, scf_max_iter=150)
        assert scf['converged'] and scf['gap'] > 0
        assert (s.get_i('real_gamma'), s.get_i('dual_grid')) == (real, dual)
        fields = {k: s.array(k, float, s.nfft) for k in ('rho', 'tau', 'veff')}
        if not real:
            psi = s.array('psi', complex, (s.nk, 8, s.npw_pad))
        x, c = _sr_reference(s, fields['rho'], fields['tau'], libxc)
        out = s.tenxc_base()
        np.testing.assert_allclose([out['e_x_sr_semilocal'], out['e_c_sr_semilocal']], [x, c],
                                   atol=1.e-10, rtol=0.)
        # EXX has its own orbital oracle. Here use (full + LR)/2 and rebuild the
        # rest without subtracting XC from the reported SCF energy.
        expected = scf['e_one'] + scf['e_hartree'] + scf['e_ewald'] + .5 * (out['e_x'] + out['e_x_lr'] + x + c)
        assert abs(out['e_base'] - expected) < 1.e-10
        for k, before in fields.items():
            np.testing.assert_array_equal(s.array(k, float, s.nfft), before)
        if not real:
            np.testing.assert_array_equal(s.array('psi', complex, psi.shape), psi)
        assert s.get_d('energy') == scf['energy'] and s.get_d('e_xc') == scf['e_xc']
        s.set_positions(s.frac + [[0., 0., 0.], [.01, 0., 0.]])
        with pytest.raises(LoupDFTError, match='converged SCF'):
            s.tenxc_base()


def test_frozen_base_rejects_other_references():
    with System(**util.silicon(), ecut=10., xc='pbe') as s:
        with pytest.raises(LoupDFTError, match='r2SCAN'):
            s.tenxc_base()
    # F has NLCC. Adding U to its 2p shell must also be rejected, independently of e_U.
    for kw, reason in (({}, 'NLCC'), ({'hubbard_u:1': .2, 'hubbard_shell:1': '2P'}, 'Hubbard U')):
        with System(**util.lif(), ecut=18., nbands=10, xc='r2scan', **kw) as s:
            with pytest.raises(LoupDFTError, match=reason):
                s.tenxc_base()
