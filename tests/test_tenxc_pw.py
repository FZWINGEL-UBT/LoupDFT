"""TenXC orbital refinement in the full plane-wave basis, independent of the parent solver."""

import numpy as np
import pytest

from loupdft._lib import LoupDFTError
from loupdft.system import System

import util


def _refine(mesh, shift, real):
    with System(**util.silicon(displace=.02), ecut=10., nbands=8, kmesh=mesh, kshift=shift,
                symmetry=False, real_gamma=real, xc='r2scan', precision='double', eigensolver='lobpcg') as s:
        scf = s.scf(scf_etol=1.e-11, scf_rtol=1.e-9, scf_max_iter=150)
        assert scf['converged'] and scf['gap'] > 0 and s.get_i('real_gamma') == real
        fields = {k: s.array(k, float, s.nfft) for k in ('rho', 'tau', 'veff')}
        if not real:
            waves = s.array('psi', complex, (s.nk, 8, s.npw_pad))
        forces = s.forces()['forces']

        def check_parent():
            assert s.get_d('energy') == scf['energy']
            for k, before in fields.items():
                np.testing.assert_array_equal(s.array(k, float, s.nfft), before)
            if not real:
                np.testing.assert_array_equal(s.array('psi', complex, waves.shape), waves)
            np.testing.assert_allclose(s.forces()['forces'], forces, atol=1.e-12, rtol=0.)

        # Exhaust the budget *after* a private eigensolve; never return a correlation
        # energy for the unconverged proposal or leave its fields bound in the parent.
        with pytest.raises(LoupDFTError, match='TenXC PW: orbital SCF did not converge'):
            s.tenxc(orbital_space='pw', max_iter=2, gtol=1.e-12)
        check_parent()
        gtol = 1.e-8
        out = s.tenxc(orbital_space='pw', max_iter=80, etol=1.e-10, gtol=gtol)
        check_parent()
        assert abs(out['last_de']) <= 1.e-10 and out['gap'] > 0
        assert 0. <= out['full_residual'] <= gtol
        assert 0. <= out['virtual_residual'] <= gtol
        assert out['residual'] <= out['full_residual'] + 1.e-12
        assert out['outside_residual'] <= out['full_residual'] + 1.e-12
        return out


def test_pw_gamma_packed_and_complex():
    packed, full = (_refine((1, 1, 1), (0, 0, 0), real) for real in (1, 0))
    # The independent starts and the half-sphere metric must give the same physical
    # subspaces, including the empty levels entering the gap, singles and response.
    for key in ('e_scf', 'gap', 'e_base', 'e_c_rse', 'e_c_drpa', 'e_c_sr_os', 'e_tot'):
        assert abs(packed[key] - full[key]) < 2.e-7, key


def test_pw_shifted_complex_mesh():
    out = _refine((2, 1, 1), (1, 0, 0), 0)
    # The orbital functional contains LR exact exchange only. The 50% SR exact
    # exchange belongs to the target, not to the variational PW solve.
    expected = (out['e_one'] + out['e_hartree'] + out['e_ewald'] + out['e_x_lr']
                + out['e_x_sr_semilocal'] + .5 * out['e_c_sr_semilocal'])
    assert abs(out['e_scf'] - expected) < 1.e-10
