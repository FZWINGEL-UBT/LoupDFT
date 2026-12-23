"""Opt-in variational triangle energy for closed-shell GIAO magnetic response.

For one-spin occupied amplitudes psi at the three vertices, gamma = psi psi^H.
The cyclic product is a third-order Bargmann invariant (V. Bargmann, J. Math.
Phys. 5, 862 (1964), doi:10.1063/1.1704188). The *squared imaginary part*
penalty and the finite stencil below are hypotheses, not a fit to shieldings.
Positive density regularization keeps nodes harmless without dividing by a
link or taking its phase. Energies are in Hartree and coordinates in bohr.
"""

import ctypes
from dataclasses import dataclass

import numpy as np


def loop_energy(psi, weights, density_floor=0.01):
    """Finite-field 1/2 sum w Im(gamma12 gamma23 gamma31)^2 / prod(rho+floor)^2.

    ``psi`` has shape (ntriangle, 3, nocc), including the London phase. The
    product of diagonal densities makes the loop dimensionless. At a real
    state its denominator is needed only at order zero for the Hessian.
    """
    psi = np.asarray(psi)
    w = np.asarray(weights, float)
    if psi.ndim != 3 or psi.shape[1] != 3 or w.shape != (len(psi),):
        raise ValueError("need three vertices and a weight per triangle")
    if not np.isfinite(density_floor) or density_floor <= 0 or np.any(w < 0) or not np.isfinite(w).all():
        raise ValueError("need a positive density floor and finite nonnegative weights")
    rho = np.einsum("tvi,tvi->tv", psi, psi.conj()).real
    prod = np.einsum("ti,ti->t", psi[:, 0], psi[:, 1].conj())
    for i, j in ((1, 2), (2, 0)):
        prod *= np.einsum("ti,ti->t", psi[:, i], psi[:, j].conj())
    ell = prod.imag / np.prod(rho + density_floor, axis=1)
    return float(.5 * w @ (ell * ell))


class _LoopData(ctypes.Structure):
    _fields_ = [("count", ctypes.c_int), ("density_floor", ctypes.c_double),
                ("weights", ctypes.c_void_p), ("points", ctypes.c_void_p),
                ("centres", ctypes.c_void_p), ("ao", ctypes.c_void_p)]


def _transverse(axis, offsets, azimuths):
    """A regular azimuth ring locked to a nonzero transverse circular moment.

    The auxiliary lab frame drops out: the m-th moment fixes the phase modulo
    2pi/m, so use a multiple of m points. A mirror reverses the traversal. On
    a linear environment there is no preferred phase; integrate the full ring
    (the trapezoid rule integrates all harmonics below its order exactly).
    """
    e = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
    e /= np.linalg.norm(e)
    f = np.cross(axis, e)
    z = offsets @ e + 1j * (offsets @ f)
    scale = np.abs(z).max()
    phase = 0.
    if scale > 1e-10:
        z /= scale
        # Equal environments (e.g. C3 symmetry about a C-H axis) need more
        # than the dipole. Power sums through the number of neighbours suffice.
        for order in range(1, len(z) + 1):
            moment = (z ** order).sum()
            if abs(moment) > 1e-9:
                phase = np.angle(moment) / order
                azimuths = ((azimuths + order - 1) // order) * order
                break
    theta = phase + 2 * np.pi * np.arange(azimuths) / azimuths
    return np.cos(theta)[:, None] * e + np.sin(theta)[:, None] * f


@dataclass(frozen=True)
class LoopConfig:
    """Compact off-centre triangles for ``molecular_nmr.shielding(loop=...)``.

    ``strength`` bounds the total weight per atom in Ha, ``radii`` are the
    triangle circumradii, ``cutoff`` bounds the neighbour search, and
    ``density_floor`` is a one-spin density (bohr^-3). ``azimuths`` is the
    minimum angular order about a bond axis. Zero strength disables the term.
    """
    strength: float = 1.
    radii: tuple[float, ...] = (.6, 1.2)
    cutoff: float = 5.
    density_floor: float = .01
    azimuths: int = 12

    def __post_init__(self):
        object.__setattr__(self, "radii", tuple(float(r) for r in self.radii))
        if not np.isfinite(self.strength) or self.strength < 0:
            raise ValueError("loop strength must be finite and nonnegative")
        if not self.radii or not all(np.isfinite(v) and v > 0 for v in
                                     (*self.radii, self.cutoff, self.density_floor)):
            raise ValueError("loop radii, cutoff and density_floor must be finite and positive")
        if not isinstance(self.azimuths, (int, np.integer)) or self.azimuths < 4:
            raise ValueError("loop azimuths must be an integer >= 4")

    def triangles(self, centres):
        """Return points (ntriangle, 3, 3) and weights for independent sites.

        Use up to twelve local bond axes, not triples of atoms. The thirteenth
        distance acts as an extra smooth cutoff so tied shells are never split
        by atom index. Only the first coordination shell supplies axes, but
        farther neighbours within the cutoff can orient the angular rule.
        """
        from scipy.spatial import cKDTree

        xyz = np.asarray(centres, float)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError("loop centres must be an (n,3) array")
        distances, indices = cKDTree(xyz).query(xyz, k=14, distance_upper_bound=self.cutoff)
        blocks, weights = [], []
        radii = np.asarray(self.radii)
        for centre, d, ids in zip(xyz, distances, indices):
            if d[1] == 0:
                raise ValueError("loop axes require distinct atom centres")
            outer = min(self.cutoff, d[-1])
            near = (d > 0) & (d < outer * (1. - 1e-12))
            offsets = xyz[ids[near]] - centre
            reach = min(outer, 1.7 * d[1])
            lengths = d[near]
            # Neighbours crossing the outer shell must also leave the angular
            # moments smoothly, not merely lose their own triangle weight.
            frame = offsets * (1. - (lengths[:, None] / outer)**2)**2
            taper = np.maximum(0., 1. - (lengths / reach)**2)**2
            factor = self.strength / (len(radii) * max(1., taper.sum()))
            for vec, length, weight in zip(offsets, lengths, taper):
                if weight < 1e-24:
                    continue
                axis = vec / length
                perp = _transverse(axis, frame, self.azimuths)
                # Equilateral, all vertices off the bond axis. Reversing the
                # axis interchanges two vertices and has no energetic effect.
                a = np.sqrt(.75) * axis
                tri = np.stack((.5 * perp + a, .5 * perp - a, -perp), axis=1)
                blocks.append((centre + radii[:, None, None, None] * tri).reshape(-1, 3, 3))
                weights.append(np.full(len(radii) * len(perp), factor * weight / len(perp)))
        if not blocks:
            return np.empty((0, 3, 3)), np.empty(0)
        return np.concatenate(blocks), np.concatenate(weights)

    def prepare(self, mol):
        """Collocate real AOs once; London/metric derivatives and CG stay on device."""
        from pyscf.gto.mole import ATOM_OF

        xyz = mol.atom_coords()
        triangles, weights = self.triangles(xyz)
        if not len(weights):
            return None
        points = triangles.reshape(-1, 3)
        centres = xyz[np.repeat(mol._bas[:, ATOM_OF], np.diff(mol.ao_loc_nr()))]
        ao = np.asfortranarray(mol.eval_gto("GTOval", points))
        data = _LoopData(len(weights), self.density_floor, weights.ctypes.data, points.ctypes.data,
                         centres.ctypes.data, ao.ctypes.data)
        # Raw ctypes addresses don't retain the arrays until the C call.
        data.arrays = weights, points, centres, ao
        return data
