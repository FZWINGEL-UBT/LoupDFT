"""The density grid's transforms of real fields: real-to-complex transforms on half of the spectrum
(rho_real_fft = 1, the default) against complex transforms of the whole box (0). Odd and even grids, fields
that are not Hermitian on the sphere (the real part is what both give), the second spin of an odd grid (not
on a 16-byte boundary), and the transfer between the density grid and the wavefunctions' own grid."""

import numpy as np
import pytest

from loupdft.system import System

import util

TIGHT = dict(scf_etol=1e-11, scf_rtol=1e-9, eig_tol_floor=1e-10)


@pytest.mark.parametrize("dims", [(24, 25, 27), (25, 24, 30), (27, 30, 24), (30, 30, 30), (25, 27, 45)])
def test_real_transforms_of_the_density_grid_equal_the_complex_ones(dims):
    st = util.triclinic_sio()
    out = {}
    for real in (1, 0):
        with System(ecut=5.0, nbands=12, fft1=dims[0], fft2=dims[1], fft3=dims[2], rho_real_fft=real, **st) as s:
            assert s.get_i("rho_real_fft") == real and s.fft_dims == dims
            rng = np.random.default_rng(17)
            n, ng = s.nfft, s.ng
            fg = rng.standard_normal(ng) + 1j * rng.standard_normal(ng)  # not Hermitian: the real part is taken
            fr = rng.standard_normal(n)
            h = rng.standard_normal((3, n))
            out[real] = [s.op("g_to_r", fg, np.float64, (n,)), s.op("r_to_g", fr, np.complex128, (ng,)),
                         s.op("grad", fg, np.float64, (3, n)), s.op("div", h, np.complex128, (ng,))]
            # back and forth: a field of the sphere is reproduced
            back = s.op("r_to_g", out[real][0], np.complex128, (ng,))
            again = s.op("g_to_r", back, np.float64, (n,))
            assert np.abs(again - out[real][0]).max() < 1e-12 * np.abs(out[real][0]).max()
    for got, ref in zip(out[1], out[0]):
        assert np.abs(got - ref).max() < 2e-13 * np.abs(ref).max(), np.abs(got - ref).max() / np.abs(ref).max()


@pytest.mark.parametrize("case", ["r2scan_spin_odd_grid", "pbe_dual_grid", "r2scan_kpoints"])
def test_a_calculation_with_real_transforms_equals_the_one_with_complex_ones(case):
    st = util.triclinic_sio()
    kw = dict(ecut=12.0, nbands=12)
    scf = {}
    if case == "r2scan_spin_odd_grid":
        # two spins on an odd grid: the second spin's fields start between 16-byte boundaries
        kw.update(xc="r2scan", nspin=2, smearing="gaussian", fft1=45, fft2=45, fft3=45, nbands=14)
        scf.update({"smearing_width": 0.01, "start_mag:0": 0.2})
    elif case == "pbe_dual_grid":
        kw.update(xc="pbe", ecut=8.0, ecut_rho=80.0)  # the wavefunctions' own grid: fields carried between two
    else:
        kw.update(xc="r2scan", kpts=np.array([[0.11, -0.23, 0.31], [0.40, 0.17, -0.05]]), weights=np.array([0.5, 0.5]))
    out = {}
    for real in (1, 0):
        with System(rho_real_fft=real, **kw, **st) as s:
            if case == "pbe_dual_grid":
                assert s.get_i("dual_grid") == 1
            r = s.scf(**TIGHT, **scf)
            assert r["converged"]
            out[real] = (r, s.forces_and_stress())
    (r, f), (r0, f0) = out[1], out[0]
    assert abs(r["energy"] - r0["energy"]) < 2e-9
    assert np.abs(f["forces"] - f0["forces"]).max() < 2e-7 and np.abs(f["stress"] - f0["stress"]).max() < 2e-8
