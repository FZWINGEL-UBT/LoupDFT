"""Restricted common-RI energy stationarity and signed-density isolation."""

import numpy as np
from pyscf import gto

from loupdft.tenxc_v7 import TenXCV7, _vxc_v7_rks


# Synthetic centred 1.5 Å bond. The large occupied/virtual block can hide a
# sizeable gradient behind a small AO maximum.
_PN = 'P 0 0 .75; N 0 0 -.75'


def test_v10_stationary_returned_orbitals():
    mol = gto.M(atom=_PN, basis='pcSseg-2', verbose=0)
    with TenXCV7.v10(mol, auxbasis='def2-universal-jkfit', grid_level=3,
                     conv_tol=1.e-10, conv_tol_grad=1.e-7) as tx:
        scf = tx.run_scf_only()
        assert tx.result.converged
        no = mol.nelectron // 2
        co, cv = tx.mo_coeff[:, :no], tx.mo_coeff[:, no:]
        fock, energy, _, _ = tx._fock_rks(co)
        assert abs(energy - scf) < tx.conv_tol
        assert np.linalg.norm(4. * cv.T @ fock @ co) < tx.conv_tol_grad

        # A nonstationary rotation checks the normalization and the signed XC
        # potential without relying on cancellation at a stationary point.
        def rotated(angle):
            c, s = np.cos(angle), np.sin(angle)
            u = c * co[:, -1] + s * cv[:, 0]
            du = c * cv[:, 0] - s * co[:, -1]
            f, e, _, _ = tx._fock_rks(np.column_stack((co[:, :-1], u)))
            return e, 4. * du @ f @ u

        theta, h = .015625, 1.e-3
        _, gradient = rotated(theta)
        lo2, lo1, hi1, hi2 = (rotated(theta + j*h)[0] for j in (-2, -1, 1, 2))
        fd = (8. * (hi1 - lo1) - (hi2 - lo2)) / (12. * h)
        assert abs(fd - gradient) < tx.conv_tol_grad


def test_v10_signed_bulk_isolated_from_legacy_log_rpa():
    # Match the density, scales, log screening and grid exactly. Only the common
    # RI functional has a signed counterterm. Resetting the XC context must
    # disable it even while the common Coulomb fit remains alive.
    mol = gto.M(atom=_PN, basis='6-31g', verbose=0)
    kw = dict(auxbasis='def2-universal-jkfit', coarse_grid_level=None, grid_level=1)
    with TenXCV7.v10(mol, **kw) as tx:
        tx.build()
        x = np.sqrt(2.) * tx._eigh(tx.h)[1][:, :mol.nelectron // 2]
        scales = dict(a_sr=tx.a_sr, delta_srx=tx.delta_srx, omega_f=tx.omega_f,
                      omega_x=tx.omega_x, omega_lo=tx.omega_lo, omega_hi=tx.omega_hi,
                      c_mr_os=tx.c_mr_os, mr_beta=tx.mr_beta)

        def xc(model):
            return _vxc_v7_rks(model.fit_j, x, x_scale=1. - model.a_sr, c_scale=1.,
                               omega_x=model.omega_x, omega_lo=model.omega_lo,
                               omega_hi=model.omega_hi, c_mr_os=model.c_mr_os)[:2]

        with TenXCV7.v8(mol, **kw, **scales, use_thc=False, for_response=True,
                        fxc_mode='drpa', unpaired_sosex='none', lr_compress=0.) as legacy:
            legacy.build()
            tx._sync_v72_xc()
            legacy._sync_v72_xc()
            vc, ec = xc(tx)
            vl, el = xc(legacy)
            assert abs(ec - el) > 1.e-6
            assert np.max(abs(vc - vl)) > 1.e-6
            for model in (tx, legacy):
                model.fit_j.set_v72_xc(0., 0., 0)
            (va, ea), (vb, eb) = xc(tx), xc(legacy)
            np.testing.assert_allclose(va, vb, rtol=0., atol=1.e-10)
            assert abs(ea - eb) < 1.e-10
            tx._sync_v72_xc()
            vr, er = xc(tx)
            np.testing.assert_allclose(vr, vc, rtol=0., atol=1.e-10)
            assert abs(er - ec) < 1.e-10
