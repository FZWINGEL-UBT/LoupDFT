"""A LoupDFT calculation (the ``ldft_system`` handle)."""

from __future__ import annotations

import ctypes
from typing import Sequence

import numpy as np

from ._lib import check, lib, ptr


class System:
    """Builds and commits an ``ldft_system``.

    cell: (3, 3) rows are lattice vectors in Bohr. species: UPF paths. atom_species: index per atom.
    frac: (natoms, 3) fractional coordinates. ecut in Hartree. kpts: (nk, 3) fractional, weights sum to 1.
    Further keyword parameters are passed by name (integers, reals, strings).
    """

    def __init__(self, cell, species: Sequence[str], atom_species, frac, ecut: float, kpts=None, weights=None,
                 **params):
        L = lib()
        L.ldft_system_new.restype = ctypes.c_void_p
        self._h = ctypes.c_void_p(L.ldft_system_new())
        if not self._h:
            raise MemoryError("ldft_system_new failed")
        self.cell = np.ascontiguousarray(cell, dtype=np.float64).reshape(3, 3)
        self.species = [str(p) for p in species]
        self.atom_species = np.ascontiguousarray(atom_species, dtype=np.int32)
        self.frac = np.ascontiguousarray(frac, dtype=np.float64).reshape(-1, 3)
        self.ecut = float(ecut)
        check(L.ldft_system_set_cell(self._h, ptr(self.cell)))
        for p in self.species:
            check(L.ldft_system_add_species(self._h, p.encode()))
        check(L.ldft_system_set_atoms(self._h, len(self.atom_species), ptr(self.atom_species), ptr(self.frac)))
        if kpts is not None:
            self.kpts = np.ascontiguousarray(kpts, dtype=np.float64).reshape(-1, 3)
            self.weights = (np.full(len(self.kpts), 1.0 / len(self.kpts)) if weights is None
                            else np.ascontiguousarray(weights, dtype=np.float64))
            check(L.ldft_system_set_kpoints(self._h, len(self.kpts), ptr(self.kpts), ptr(self.weights)))
        else:
            self.kpts = np.zeros((1, 3))
            self.weights = np.ones(1)
        self.set(ecut=self.ecut, **params)
        check(L.ldft_system_commit(self._h))

    def set(self, **params):
        L = lib()
        for key, val in params.items():
            k = key.encode()
            if isinstance(val, str):
                check(L.ldft_system_set_s(self._h, k, val.encode()))
            elif isinstance(val, (bool, int, np.integer)):
                check(L.ldft_system_set_i(self._h, k, int(val)))
            else:
                check(L.ldft_system_set_d(self._h, k, ctypes.c_double(float(val))))

    def close(self):
        if getattr(self, "_h", None):
            lib().ldft_system_free(self._h)
            self._h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---- introspection ----
    def get_i(self, key: str) -> int:
        v = ctypes.c_int64()
        check(lib().ldft_system_get_i(self._h, key.encode(), ctypes.byref(v)))
        return v.value

    def get_d(self, key: str) -> float:
        v = ctypes.c_double()
        check(lib().ldft_system_get_d(self._h, key.encode(), ctypes.byref(v)))
        return v.value

    def array(self, name: str, dtype, shape, index: int = 0) -> np.ndarray:
        out = np.empty(shape, dtype=dtype)
        check(lib().ldft_system_get_array(self._h, name.encode(), index, ptr(out), ctypes.c_int64(out.nbytes)))
        return out

    @property
    def fft_dims(self):
        return (self.get_i("fft1"), self.get_i("fft2"), self.get_i("fft3"))

    @property
    def nk(self):
        return self.get_i("nk")

    @property
    def npw_pad(self):
        return self.get_i("npw_pad")

    @property
    def ng(self):
        return self.get_i("ng")

    def npw(self, ik: int) -> int:
        return self.get_i(f"npw:{ik}")
