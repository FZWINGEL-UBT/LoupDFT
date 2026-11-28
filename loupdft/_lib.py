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


def lib() -> ctypes.CDLL:
    global _lib
    if _lib is None:
        path = lib_path()
        if not path.exists():
            raise LoupDFTError(f"libloupdft.so not found at {path}; build it or set LOUPDFT_LIB")
        _lib = ctypes.CDLL(str(path))
        _lib.ldft_version.restype = ctypes.c_char_p
        _lib.ldft_last_error.restype = ctypes.c_char_p
    return _lib


def check(status: int) -> None:
    if status != 0:
        raise LoupDFTError(lib().ldft_last_error().decode(errors="replace"))


def ptr(a: np.ndarray):
    """Pointer to a C-contiguous array's data."""
    assert a.flags["C_CONTIGUOUS"], "array must be C-contiguous"
    return a.ctypes.data_as(ctypes.c_void_p)


def version() -> str:
    return lib().ldft_version().decode()
