"""Gate G0, part 1: device reductions and the dense batched FFT against NumPy."""

import numpy as np
import pytest

from loupdft import hooks


def test_the_device_reduction_matches_a_host_dot_product():
    rng = np.random.default_rng(1)
    for n in (1, 127, 128, 129, 100_003, 1_500_000):
        x = rng.standard_normal(n)
        y = rng.standard_normal(n)
        ref = float(np.dot(x, y))
        got = hooks.reduce_dot(x, y)
        assert abs(got - ref) <= 1e-13 * np.sqrt(n) * max(1.0, abs(ref)), n


def test_the_device_reduction_is_reproducible_bit_for_bit():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(400_001)
    y = rng.standard_normal(400_001)
    vals = {hooks.reduce_dot(x, y) for _ in range(5)}
    assert len(vals) == 1


@pytest.mark.parametrize("shape", [(8, 8, 8), (12, 10, 9), (15, 16, 18), (7, 11, 13)])
@pytest.mark.parametrize("batch", [1, 3])
def test_the_dense_fft_matches_numpy_in_double_precision(shape, batch):
    rng = np.random.default_rng(3)
    x = rng.standard_normal((batch, *shape)) + 1j * rng.standard_normal((batch, *shape))
    n = np.prod(shape)
    fwd = hooks.fft3d(x, -1)
    inv = hooks.fft3d(x, +1)
    ref_f = np.fft.fftn(x, axes=(1, 2, 3))
    ref_i = np.fft.ifftn(x, axes=(1, 2, 3)) * n
    assert np.abs(fwd - ref_f).max() <= 1e-13 * np.abs(ref_f).max()
    assert np.abs(inv - ref_i).max() <= 1e-13 * np.abs(ref_i).max()


def test_the_dense_fft_matches_numpy_in_single_precision():
    rng = np.random.default_rng(4)
    shape = (2, 12, 10, 9)
    x = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    fwd = hooks.fft3d(x, -1)
    ref = np.fft.fftn(x.astype(np.complex128), axes=(1, 2, 3))
    assert fwd.dtype == np.complex64
    assert np.abs(fwd - ref).max() <= 2e-6 * np.abs(ref).max()
