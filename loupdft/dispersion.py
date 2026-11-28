"""DFT-D3(BJ) dispersion correction through simple-dftd3 (the `dftd3` package).

The blueprint's first-stage choice: the library gives Grimme's D3 with Becke-Johnson damping, its forces
and its virial on the host in milliseconds; the correction is a function of the geometry alone, so it is
added to the results of the self-consistent calculation.

Hartree atomic units; the stress follows the engine's convention sigma = -(1/Omega) dE/d eps.
"""

from __future__ import annotations

import numpy as np

# engine functional -> name of the damping parameter set
D3_METHODS = {"pbe": "pbe", "pbe_qe": "pbe", "r2scan": "r2scan"}


def available() -> bool:
    try:
        import dftd3.interface  # noqa: F401
    except ImportError:
        return False
    return True


def d3(cell, numbers, frac, xc: str = "pbe") -> dict:
    """D3(BJ) energy (Ha), forces (natoms, 3) in Ha/Bohr and stress (3, 3) in Ha/Bohr^3.

    cell: lattice vectors as rows (Bohr); numbers: atomic numbers; frac: fractional coordinates.
    """
    from dftd3.interface import DispersionModel, RationalDampingParam

    if xc not in D3_METHODS:
        raise ValueError(f"no D3(BJ) parameters for the functional '{xc}' (have: {sorted(D3_METHODS)})")
    cell = np.asarray(cell, dtype=float).reshape(3, 3)
    pos = np.asarray(frac, dtype=float).reshape(-1, 3) @ cell
    model = DispersionModel(np.asarray(numbers, dtype=int), pos, lattice=cell, periodic=np.array([True, True, True]))
    res = model.get_dispersion(RationalDampingParam(method=D3_METHODS[xc]), grad=True)
    vol = abs(np.linalg.det(cell))
    virial = np.asarray(res["virial"])  # dE / d eps
    return {"energy": float(res["energy"]), "forces": -np.asarray(res["gradient"]),
            "stress": -0.5 * (virial + virial.T) / vol}
