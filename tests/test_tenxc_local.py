"""Periodic TenXC: the non-Fock GKS operator is the derivative at the *current* orbitals."""

import numpy as np
import pytest

from loupdft.system import System

import util


def _apply(s, psi, target):
    op = 'tenxc_local_target' if target else 'tenxc_local'
    result = s.op(op, psi, np.float64, (2 * psi.size + 5,))
    return result[:-5].view(complex).reshape(psi.shape), result[-5:]


@pytest.mark.parametrize('mesh,real,dual', [((1, 1, 1), 1, 1), ((2, 1, 1), 0, 0)])
def test_local_hamiltonian_derivative(mesh, real, dual):
    with System(**util.silicon(displace=.02), ecut=10., ecut_rho=80. if dual else 40.,
                kmesh=mesh, symmetry=False, real_gamma=real, dual_grid=dual, nbands=8,
                xc='r2scan', precision='double', eigensolver='lobpcg') as s:
        scf = s.scf(scf_etol=1.e-11, scf_rtol=1.e-9, scf_max_iter=150)
        assert scf['converged'] and scf['gap'] > 0
        assert (s.get_i('real_gamma'), s.get_i('dual_grid')) == (real, dual)
        fields = {k: s.array(k, float, s.nfft) for k in ('rho', 'tau', 'veff', 'vtau')}

        def parent_waves():
            shape = (s.nk, 8, s.npw_pad)
            return s.op('gamma_psi', np.empty(0), complex, shape) if real else s.array('psi', complex, shape)

        psi = parent_waves()
        _, start = _apply(s, psi, False)
        np.testing.assert_allclose(start[:3], [scf[k] for k in ('e_one', 'e_hartree', 'e_ewald')],
                                   atol=1.e-10, rtol=0.)

        k = s.nk - 1
        occupied = np.count_nonzero(scf['occupations'][k]) - 1
        empty = occupied + 1
        phase = 1. if real else np.exp(.71j)

        def rotate(angle):
            waves = psi.copy()
            a, b = np.cos(angle), np.sin(angle)
            waves[k, occupied] = a * psi[k, occupied] + b * phase * psi[k, empty]
            waves[k, empty] = a * psi[k, empty] - b * np.conj(phase) * psi[k, occupied]
            return waves

        angle, step = .175, .0002
        rotated = rotate(angle)
        tangent = phase * rotated[k, empty]
        for target in (False, True):
            hx, parts = _apply(s, rotated, target)
            if not target:
                reference = parts
            else:
                # Only the Hamiltonian changes: the two raw SR integrals and E_one must not.
                np.testing.assert_allclose(parts, reference, atol=1.e-10, rtol=0.)
            for ik, h in enumerate(hx):
                assert np.all(h[:, s.npw(ik):] == 0)
                matrix = rotated[ik].conj() @ h.T
                np.testing.assert_allclose(matrix, matrix.conj().T, atol=1.e-11, rtol=0.)

            def energy(offset):
                _, terms = _apply(s, rotate(angle + step * offset), target)
                return terms @ [1., 1., 1., .5 if target else 1., .5]

            finite = (energy(-2) - 8 * energy(-1) + 8 * energy(1) - energy(2)) / (12 * step)
            predicted = (4. / s.nk) * np.vdot(tangent, hx[k, occupied]).real
            assert abs(finite - predicted) < 1.e-8
        for key, value in fields.items():
            np.testing.assert_array_equal(s.array(key, float, s.nfft), value)
        np.testing.assert_array_equal(parent_waves(), psi)
