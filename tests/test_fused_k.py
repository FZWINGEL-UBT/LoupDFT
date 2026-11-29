"""The fused transforms of complex wavefunctions (any k-points): y-z transforms on the occupied x slabs, and
the transforms along x with the local product in one kernel. Without the meta-GGA term one grid per
wavefunction; with it the pair (psi, T psi), whose lines exchange their samples inside a warp. Against the
dense library transforms of the same grid (fft_fused = 0), for every generated line length."""

import numpy as np
import pytest

from loupdft.system import System

import util

KPTS = np.array([[0.11, -0.23, 0.31], [0.40, 0.17, -0.05]])
WEIGHTS = np.array([0.5, 0.5])
LENGTHS = [16, 18, 20, 24, 25, 27, 30, 32, 36, 40, 45, 48, 50, 54, 60, 64, 72, 75, 80, 81, 90, 96, 100, 108]


def random_waves(s, nb, rng, nspin):
    """x[nks, nb, npw_pad] with zero padding."""
    x = np.zeros((nspin * s.nk, nb, s.npw_pad), complex)
    for ks in range(nspin * s.nk):
        npw = s.npw(ks % s.nk)
        x[ks, :, :npw] = rng.standard_normal((nb, npw)) + 1j * rng.standard_normal((nb, npw))
    return x


def cat(*arrays):
    return np.concatenate([np.ascontiguousarray(a).ravel().view(np.uint8) for a in arrays])


def default_fft(ecut, st, cache={}):
    if ecut not in cache:
        with System(ecut=ecut, nbands=12, kpts=KPTS, weights=WEIGHTS, **st) as s:
            cache[ecut] = tuple(s.get_i(k) for k in ("fft1", "fft2", "fft3"))
    return cache[ecut]


@pytest.mark.parametrize("n1", LENGTHS)
def test_the_fused_transforms_of_complex_wavefunctions_equal_the_dense_ones(n1):
    st = util.triclinic_sio()
    ecut = next(e for e in (7.0, 4.0, 2.5, 1.5) if default_fft(e, st)[0] <= n1)
    dims = dict(fft1=n1, fft2=default_fft(ecut, st)[1], fft3=default_fft(ecut, st)[2])
    out = {}
    coop = 2 if n1 % 2 == 0 and n1 >= 40 else 0
    for fused, cp in {(2, 0), (2, coop), (0, 0)}:
        # two k-points and two spins: a chunk of the batch crosses k-points and the spin boundary; the
        # y-z plane is not a multiple of the 16 positions of a warp in general (nor of the 8 or 16 lines of a
        # warp of lane-split lines, fft_coop)
        with System(ecut=ecut, nspin=2, fft_batch=5, nbands=12, kpts=KPTS, weights=WEIGHTS, fft_fused=fused,
                    fft_coop=cp, smearing="gaussian", **dims, **st) as s:
            assert s.get_i("fft1") == n1 and s.get_i("fft_fused") == fused and s.get_i("real_gamma") == 0
            assert s.get_i("fft_coop") == (cp if fused else 0)
            rng = np.random.default_rng(89)
            x = random_waves(s, 7, rng, 2)
            veff = rng.standard_normal((2, s.nfft))
            vtau = rng.standard_normal((2, s.nfft))
            out[fused, cp] = [s.op("apply_h_local", cat(veff, x), np.complex128, x.shape),
                          s.op("apply_h_tau", cat(veff, vtau, x), np.complex128, x.shape),
                          s.op("apply_h_local32", cat(veff, x), np.complex64, x.shape),
                          s.op("apply_h_tau32", cat(veff, vtau, x), np.complex64, x.shape)]
            for ks in range(4):  # the padding stays empty
                assert all(np.all(o[ks, :, s.npw(ks % 2):] == 0) for o in out[fused, cp])
    for key in {(2, 0), (2, coop)}:
        for k, (got, ref) in enumerate(zip(out[key], out[0, 0])):
            scale = np.abs(ref).max()
            assert np.abs(got - ref).max() < (1e-12 if k < 2 else 2e-5) * scale, (n1, key, k)


@pytest.mark.parametrize("n1", LENGTHS)
def test_the_fused_density_of_complex_wavefunctions_equals_the_dense_one(n1):
    # the y-z transforms of the occupied slabs and the x transforms adding w |psi|^2 into partial densities,
    # for the wavefunctions whose weight is not zero, in both precisions
    st = util.triclinic_sio()
    ecut = next(e for e in (7.0, 4.0, 2.5, 1.5) if default_fft(e, st)[0] <= n1)
    dims = dict(fft1=n1, fft2=default_fft(ecut, st)[1], fft3=default_fft(ecut, st)[2])
    out = {}
    coop = 2 if n1 % 2 == 0 and n1 >= 40 else 0
    for fused, cp in {(2, 0), (2, coop), (0, 0)}:
        with System(ecut=ecut, nspin=2, fft_batch=5, nbands=12, kpts=KPTS, weights=WEIGHTS, fft_fused=fused,
                    fft_coop=cp, smearing="gaussian", **dims, **st) as s:
            rng = np.random.default_rng(97)
            x = random_waves(s, 8, rng, 2)
            w = rng.uniform(0.0, 0.5, (4, 8))
            w[:, 6:] = 0.0  # empty bands
            w[1, 2] = 0.0
            w[2, 1] = -0.01  # (cold smearing has negative occupations)
            w[3] = 0.0  # a channel without electrons
            inp = cat(w, x)
            # rho alone, then rho and tau (psi and T psi side by side), each in both precisions
            got = [s.op(op, inp, np.float64, shape) for op, shape in (
                ("density", (2, s.nfft)), ("density32", (2, s.nfft)),
                ("density_tau", (2, 2, s.nfft)), ("density_tau32", (2, 2, s.nfft)))]
            # no atomics: the same sums bit for bit
            assert np.array_equal(got[0], s.op("density", inp, np.float64, (2, s.nfft)))
            assert np.array_equal(got[2], s.op("density_tau", inp, np.float64, (2, 2, s.nfft)))
            out[fused, cp] = got
    for key in {(2, 0), (2, coop)}:
        for k, (got, ref) in enumerate(zip(out[key], out[0, 0])):
            pairs = [(got, ref)] if k < 2 else [(got[0], ref[0]), (got[1], ref[1])]
            for g, r in pairs:
                scale = np.abs(r).max()
                assert np.abs(g - r).max() < (1e-13 if k % 2 == 0 else 1e-5) * scale, (n1, key, k)
    # rho of the tau path is the rho of the density alone
    assert np.abs(out[2, 0][2][0] - out[2, 0][0]).max() < 1e-13 * np.abs(out[2, 0][0]).max()


def test_fused_complex_transforms_are_the_default_and_leave_a_calculation_unchanged():
    st = util.silicon(displace=0.03)
    build = dict(ecut=12.0, kmesh=(2, 2, 2), kshift=(1, 1, 1), symmetry=False, nbands=8)
    tight = dict(scf_etol=1e-11, scf_rtol=1e-9)
    for xc in ("pbe", "r2scan"):
        out = {}
        for fused in (2, 1, 0):
            with System(xc=xc, fft_fused=fused, **build, **st) as s:
                assert s.get_i("fft_fused") == fused, "choose a cutoff whose x length has a generated kernel"
                r = s.scf(**tight)
                assert r["converged"]
                out[fused] = (r, s.forces_and_stress())
        with System(xc=xc, **build, **st) as s:
            assert s.get_i("fft_fused") == 2
        for fused in (2, 1):
            (r, f), (r0, f0) = out[fused], out[0]
            assert abs(r["energy"] - r0["energy"]) < 2e-9, (xc, fused)
            assert np.abs(f["forces"] - f0["forces"]).max() < 2e-7
            assert np.abs(f["stress"] - f0["stress"]).max() < 2e-8
