"""Several cells at once on one GPU (the blueprint's multi-structure execution).

Every ``System`` owns its CUDA stream, library handles and device memory, and ctypes releases the GIL for
the length of each library call, so systems driven from different host threads run side by side on the
device. Small cells leave most of a GPU's multiprocessors idle between their many short kernels and host
synchronisations; run together they fill it (RTX 4000 Ada, `PLAN.md` section 9, SCF, forces and stress:
Si2, GaN and water cells 8.3 -> 14.0 per second with four threads, Si8 3x3x3 and LiF8 2x2x2 1.76 -> 2.38
per second; three threads gain as much as four or six). Results agree with one-after-another runs to
rounding (1e-13 Ha), not bit for bit.

Each thread needs device memory for its own system: ``workers`` systems must fit on the card at once.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable, Sequence

import numpy as np

from ._lib import lib
from .system import System, split_params


def map_concurrent(fn: Callable, items: Iterable, workers: int = 4) -> list:
    """``[fn(item) for item in items]`` with ``workers`` host threads at a time, results in order.

    ``fn`` builds and uses its own System(s); systems must not be shared between threads. The first item
    runs alone, so that the process-wide set-up (loading the library, the measured GEMM emulation crossover,
    the radial tables) is not measured or done under load."""
    items = list(items)
    if not items:
        return []
    lib()
    first = fn(items[0])
    if len(items) == 1 or workers <= 1:
        return [first] + [fn(it) for it in items[1:]]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        rest = list(ex.map(fn, items[1:]))
    return [first] + rest


def label(structures: Sequence[dict], workers: int = 4, forces: bool = True, stress: bool = True,
          **params) -> list[dict]:
    """Energy (and forces, stress) of many cells, ``workers`` at a time: training data for interatomic
    potentials.

    structures: dictionaries of System arguments (cell, species, atom_species, frac, and optionally kmesh,
    kshift, symmetry and build parameters such as ``dipole_correction`` or ``coulomb_truncation``); params:
    parameters common to all (ecut, xc, SCF parameters). A structure's own entries win. Returns per structure
    the SCF result's energy, converged, iterations and gap, with ``forces`` ``[natoms][3]`` (Ha/Bohr) and
    ``stress`` ``[3][3]`` (Ha/Bohr^3) as asked, plus ``dipole`` (e*Bohr), ``work_function_low`` (Ha), and
    ``work_function_high`` (Ha) when finite."""

    def one(st: dict) -> dict:
        kw = {**params, **st}
        build, run = split_params({k: v for k, v in kw.items() if k not in _SYSTEM_ARGS})
        args = {k: v for k, v in kw.items() if k in _SYSTEM_ARGS}
        with System(**args, **build) as s:
            r = s.scf(**run)
            out = {k: r[k] for k in ("energy", "converged", "iterations", "gap")}
            for k in ("dipole", "work_function_low", "work_function_high"):
                val = r.get(k)
                if val is not None and np.isfinite(val):
                    out[k] = float(val)
            if forces and stress:
                fs = s.forces_and_stress()
                out["forces"], out["stress"] = np.asarray(fs["forces"]), np.asarray(fs["stress"])
            elif forces:
                out["forces"] = np.asarray(s.forces()["forces"])
            elif stress:
                out["stress"] = np.asarray(s.stress()["stress"])
            return out

    return map_concurrent(one, structures, workers)


_SYSTEM_ARGS = ("cell", "species", "atom_species", "frac", "ecut", "kpts", "weights", "basis_cell", "kmesh", "kshift",
                "symmetry")
