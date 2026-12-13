"""ctypes binding of libloupdft.so.

The library is taken from ``LOUPDFT_LIB`` or, failing that, from the default build
folder ``~/build/loupdft/<arch>/libloupdft.so`` (``LOUPDFT_ARCH``, default ``sm_120``).
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

_lib = None


class LoupDFTError(RuntimeError):
    pass


def lib_path() -> Path:
    env = os.environ.get("LOUPDFT_LIB")
    if env:
        return Path(env)
    arch = os.environ.get("LOUPDFT_ARCH", "sm_120")
    return Path.home() / "build" / "loupdft" / arch / "libloupdft.so"


def bundled_lapack() -> str:
    """The OpenBLAS that SciPy (LP64) or NumPy (ILP64) ship in their wheels, or "" if neither has one.

    The library hands small projected eigen- and Cholesky problems to it (one thread per call): LAPACK solves a
    matrix of a few dozen rows in a fraction of the time cuSOLVER needs. Found without importing SciPy.
    """
    import importlib.util

    for package, pattern in (("scipy", "libscipy_openblas-*.so*"), ("numpy", "libscipy_openblas64_*.so*")):
        try:
            spec = importlib.util.find_spec(package)
        except (ImportError, ValueError):
            continue
        if spec is None or not spec.origin:
            continue
        libs = Path(spec.origin).resolve().parent.parent / f"{package}.libs"
        found = sorted(libs.glob(pattern))
        if found:
            return str(found[0])
    return ""


def lib() -> ctypes.CDLL:
    global _lib
    if _lib is None:
        path = lib_path()
        if not path.exists():
            raise LoupDFTError(f"libloupdft.so not found at {path}; build it or set LOUPDFT_LIB")
        _lib = ctypes.CDLL(str(path))
        _lib.ldft_version.restype = ctypes.c_char_p
        _lib.ldft_last_error.restype = ctypes.c_char_p
        _lib.ldft_host_lapack.restype = ctypes.c_char_p
        _lib.ldft_set_host_lapack.argtypes = [ctypes.c_char_p]
        _lib.ldft_set_host_lapack.restype = None
        _lib.ldft_gto_free.argtypes = [ctypes.c_void_p]
        _lib.ldft_gto_free.restype = None
        _ewald_argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_double,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        _lib.ldft_test_ewald.argtypes = _ewald_argtypes
        _lib.ldft_test_ewald.restype = ctypes.c_int
        if hasattr(_lib, "ldft_test_ewald_2d"):
            _lib.ldft_test_ewald_2d.argtypes = _ewald_argtypes
            _lib.ldft_test_ewald_2d.restype = ctypes.c_int
        # LOUPDFT_LAPACK (a path, or "none") is the library's own choice; otherwise the wheels' OpenBLAS
        if not os.environ.get("LOUPDFT_LAPACK"):
            found = bundled_lapack()
            if found:
                _lib.ldft_set_host_lapack(found.encode())
    return _lib


def release_cached_devices() -> int:
    """Free idle devices and the cached NCCL/RCCL group. Return the number of devices freed."""
    return int(lib().ldft_release_cached_devices())


def cached_devices() -> int:
    """Number of idle devices, including molecular handles kept without their arenas."""
    return int(lib().ldft_cached_devices())


def host_lapack() -> str:
    """Path of the host LAPACK the library uses for small dense problems ("" if none)."""
    return lib().ldft_host_lapack().decode()


def set_host_lapack(path: str) -> None:
    """Choose the host LAPACK ("" automatic, "none" keeps everything on the GPU); process-wide."""
    if not path and not os.environ.get("LOUPDFT_LAPACK"):
        path = bundled_lapack()
    lib().ldft_set_host_lapack(path.encode())


def check(status: int) -> None:
    if status != 0:
        raise LoupDFTError(lib().ldft_last_error().decode(errors="replace"))


def ptr(a: np.ndarray):
    """Pointer to a C-contiguous array's data."""
    assert a.flags["C_CONTIGUOUS"], "array must be C-contiguous"
    return a.ctypes.data_as(ctypes.c_void_p)


def version() -> str:
    return lib().ldft_version().decode()
