"""Python wrappers of the operator-level test hooks (``ldft_test_*``)."""

from __future__ import annotations

import ctypes

import numpy as np

from ._lib import check, lib, ptr


def fft3d(x: np.ndarray, direction: int) -> np.ndarray:
    """Batched dense 3D FFT of ``x[batch, n1, n2, n3]`` (complex128 or complex64), unnormalised."""
    assert x.ndim == 4 and x.dtype in (np.complex128, np.complex64)
    x = np.ascontiguousarray(x)
    out = np.empty_like(x)
    b, n1, n2, n3 = x.shape
    check(lib().ldft_test_fft3d(n1, n2, n3, b, direction, int(x.dtype == np.complex64), ptr(x), ptr(out)))
    return out


def reduce_dot(x: np.ndarray, y: np.ndarray) -> float:
    x = np.ascontiguousarray(x, dtype=np.float64)
    y = np.ascontiguousarray(y, dtype=np.float64)
    res = ctypes.c_double()
    check(lib().ldft_test_reduce_dot(ctypes.c_int64(x.size), ptr(x), ptr(y), ctypes.byref(res)))
    return res.value
