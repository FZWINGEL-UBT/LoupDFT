"""DFT-D3(BJ) dispersion correction through simple-dftd3 (the `dftd3` package).

The blueprint's first-stage choice: the library gives Grimme's D3 with Becke-Johnson damping, its forces
and its virial on the host in milliseconds; the correction is a function of the geometry alone, so it is
added to the results of the self-consistent calculation.

Hartree atomic units; the stress follows the engine's convention sigma = -(1/Omega) dE/d eps.

The library sums over neighbours inside fixed radii (pairs 60 Bohr, three-body terms and coordination
numbers 40 Bohr). Its energy is therefore not a smooth function of strain: along a strain scan in steps of
5e-6 the slope jumps by up to 8% of its value as atoms cross those spheres (measured on a Si2O2 cell,
28 Nov 2026), and a difference quotient agrees with the virial only to a few 1e-3. The jumps shrink
tenfold with the coordination-number radius at 8 Bohr and are unchanged by the pair radius.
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


def d3(cell, numbers, frac, xc: str = "pbe", *, gradients: bool = True) -> dict:
    """D3(BJ) energy (Ha), forces (natoms, 3) in Ha/Bohr and stress (3, 3) in Ha/Bohr^3; with
    gradients=False the energy alone (a third of the time: sixth external review, 39 -> 15 ms for 216 atoms).

    cell: lattice vectors as rows (Bohr); numbers: atomic numbers; frac: fractional coordinates.
    """
    from dftd3.interface import DispersionModel, RationalDampingParam

    if xc not in D3_METHODS:
        raise ValueError(f"no D3(BJ) parameters for the functional '{xc}' (have: {sorted(D3_METHODS)})")
    cell = np.asarray(cell, dtype=float).reshape(3, 3)
    pos = np.asarray(frac, dtype=float).reshape(-1, 3) @ cell
    model = DispersionModel(np.asarray(numbers, dtype=int), pos, lattice=cell, periodic=np.array([True, True, True]))
    res = model.get_dispersion(RationalDampingParam(method=D3_METHODS[xc]), grad=gradients)
    if not gradients:
        return {"energy": float(res["energy"])}
    vol = abs(np.linalg.det(cell))
    virial = np.asarray(res["virial"])  # dE / d eps at a fixed list of neighbours
    return {"energy": float(res["energy"]), "forces": -np.asarray(res["gradient"]),
            "stress": -0.5 * (virial + virial.T) / vol}
