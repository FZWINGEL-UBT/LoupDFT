"""Failure atomicity and band convergence of the public periodic energy."""

import ctypes

import numpy as np
import pytest

from loupdft import release_cached_devices
from loupdft._lib import LoupDFTError, lib, ptr
from loupdft.system import System

import util


TIGHT = dict(scf_etol=1.e-11, scf_rtol=1.e-9, scf_max_iter=150)


def test_plane_wave_reference_is_stationary_as_response_bands_increase():
    # Distort diamond to split the virtual multiplets. The GKS occupied solution
    # must not depend on the response cutoff, unlike the OS sum over virtuals.
    results = []
    # The upper step also exercises a slow virtual-space update near the cutoff.
    for nb in (8, 12, 16):
        with System(**util.silicon(displace=.02), ecut=10., nbands=nb, xc='r2scan', precision='double') as s:
            assert s.scf(**TIGHT)['converged']
            v = s.tenxc()
            assert v['full_residual'] <= 1.e-8 and v['virtual_residual'] <= 1.e-8
            assert abs(v['last_de']) <= 1.e-10 and v['gap'] > 0.
            assert v['ntrans'] == 4 * (nb - 4) and v['nq'] == 1
            results.append(v)
    for a, b in zip(results, results[1:]):
        for k in ('e_scf', 'e_base', 'gap'):
            assert abs(a[k] - b[k]) < 2.e-7, (k, a[k], b[k])
        for k in ('e_c_drpa', 'e_c_os_full', 'e_c_os_lr'):
            assert b[k] < a[k] < 0., (k, a[k], b[k])


def test_gamma_streamed_response_matches_resident_with_odd_virtual_tail():
    # The compact transition panel alone exceeds the small arena. Its tiles
    # cut across occupied boundaries; the last virtual in a batch can be unpaired.
    results = []
    release_cached_devices()  # a larger pooled arena would hide the streamed case
    for mb in (64., 512.):
        with System(**util.silicon(displace=.02), ecut=21., nbands=103, fft_batch=5,
                    real_gamma=1, arena_mb=mb, xc='r2scan', precision='double') as s:
            assert s.scf(**TIGHT)['converged']
            v = s.tenxc(orbital_space='bands')
            results.append(v)
    a, b = results
    assert a['ngmax'] * a['ntrans'] * 8 > 64 * 1024**2
    for k in ('e_c_drpa', 'e_c_os_full', 'e_c_os_lr', 'e_tot'):
        assert abs(a[k] - b[k]) < 1.e-10, (k, a[k], b[k])


def test_invalid_controls_and_solver_failure_leave_output_unpublished():
    with System(**util.silicon(displace=.02), ecut=10., nbands=8, xc='r2scan', precision='double') as s:
        with pytest.raises(LoupDFTError, match='converged SCF'):
            s.tenxc()
        parent = s.scf(**TIGHT)
        assert parent['converged']
        for kw in ({'orbital_space': 'auto'}, {'max_iter': 2**32 + 1}, {'ncore': 2**32}, {'ncore': .5}):
            with pytest.raises(ValueError):
                s.tenxc(**kw)
        for kw in ({'max_iter': 0}, {'gtol': np.inf}, {'etol': np.nan}, {'ncore': 4}):
            with pytest.raises(LoupDFTError):
                s.tenxc(**kw)
        # Bypass Python. Reject bad enum/counts and a non-converged solve without
        # exposing a prefix of results from any stage or destroying the parent.
        values = np.full(21, 1024.)
        counts = np.full(8, -9, dtype=np.intc)
        for space, core, steps in ((2, 0, 60), (0, -1, 60), (0, 0, 1)):
            rc = lib().ldft_system_tenxc(s._h, space, core, steps, ctypes.c_double(1.e-10),
                                         ctypes.c_double(1.e-8), ptr(values), ptr(counts))
            assert rc != 0
            assert np.all(values == 1024.) and np.all(counts == -9)
        assert parent['energy'] == s.get_d('energy')
        assert s.tenxc_base()['gap'] == parent['gap']
        s.set_positions(s.frac + [[0., 0., 0.], [.01, 0., 0.]])
        with pytest.raises(LoupDFTError, match='converged SCF'):
            s.tenxc(orbital_space='bands')


def test_reject_incompatible_references_before_solve():
    for st, xc, reason in ((util.silicon(), 'pbe', 'r2SCAN'), (util.lif(), 'r2scan', 'NLCC')):
        with System(**st, xc=xc, ecut=18., nbands=10) as s:
            with pytest.raises(LoupDFTError, match=reason):
                s.tenxc()
    with System(**util.silicon(), xc='r2scan', ecut=10., nbands=8,
                kpts=[[0., 0., 0.], [.25, 0., 0.]], precision='double') as s:
        assert s.scf(**TIGHT)['converged']
        with pytest.raises(LoupDFTError, match='mesh'):
            s.tenxc()
