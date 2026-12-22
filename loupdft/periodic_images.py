"""Periodic images for an electrostatically embedded solute (box of explicit solvent, Ewald, tin-foil boundary).

The embedding integrals see one copy of the solvent box around one solute. What the lattice adds is the image kernel

    K(r, R) = [Ewald potential at r of a unit charge at R and all its images] - 1 / |r - R|,

which has no source near the solute, so inside a sphere around the solute it is harmonic (for a neutral cell) and equals
the potential of a few hundred point charges c on a larger sphere. With P the least-squares map from potentials on the
inner sphere to those charges:

    solvent images on the solute     c = S m,     S = P K(check, R_solvent)         (m: charges and dipoles)
    solute images on the solvent     phi = S^T Phi,  Phi the solute's potential at the outer sphere
    solute images on the solute      c = W Phi,   W = P K(check, check) P^T,  E = 1/2 Phi^T W Phi

The same S in both directions keeps energy and Fock matrix consistent. S and W are set up once per geometry; during
the SCF only the charges c change, and they go through the ordinary external-site kernels (Fock and GIAO).
Ewald: Ann. Phys. 369, 253 (1921). Conducting (tin-foil) boundary; the cell must be neutral.
"""
from __future__ import annotations

import numpy as np

BOHR = 0.52917721092


def _require_neutral(qm_charge, charges):
    """The harmonic image fit has no compensating background. Allow FP32 charge reduction noise."""
    solvent = 0.0 if charges is None else float(np.sum(charges, dtype=np.float64))
    if not abs(qm_charge + solvent) <= 1e-4:
        raise ValueError(f"periodic embedding requires a neutral cell: QM {qm_charge:+g} e, "
                         f"solvent {solvent:+.8g} e; include counterions and check the solvent charge")


class PeriodicImages:
    """cell: (3, 3) or (3,), Bohr. margin: distance the inner sphere reaches beyond the outermost solute atom (Bohr);
    ratio: outer / inner sphere radius; tol: Ewald truncation."""

    def __init__(self, cell, margin: float = 5.0, ratio: float = 1.35, tol: float = 1e-9):
        cell = np.asarray(cell, dtype=np.float64)
        self.cell = np.diag(cell) if cell.ndim == 1 else cell
        self.margin, self.ratio, self.tol = float(margin), float(ratio), float(tol)
        self.volume = abs(np.linalg.det(self.cell))
        height = self.volume / np.array([np.linalg.norm(np.cross(self.cell[(i + 1) % 3], self.cell[(i + 2) % 3]))
                                         for i in range(3)])
        x = np.sqrt(-np.log(self.tol))
        self.r_cut = 0.8 * height.min()
        self.alpha = x / self.r_cut
        k_cut = 2.0 * self.alpha * x
        rec = 2.0 * np.pi * np.linalg.inv(self.cell).T
        nmax = np.ceil(k_cut * np.linalg.norm(self.cell, axis=1) / (2.0 * np.pi)).astype(int)
        g = np.stack(np.meshgrid(*[np.arange(-m, m + 1) for m in nmax], indexing="ij"), -1).reshape(-1, 3)
        half = (g[:, 0] > 0) | ((g[:, 0] == 0) & ((g[:, 1] > 0) | ((g[:, 1] == 0) & (g[:, 2] > 0))))
        k = g[half] @ rec
        k2 = np.einsum("ij,ij->i", k, k)
        self._k, k2 = k[k2 <= k_cut**2], k2[k2 <= k_cut**2]
        self._fk = 8.0 * np.pi / self.volume * np.exp(-k2 / (4.0 * self.alpha**2)) / k2   # both half spaces
        self.src = None

    def kernel(self, r, big_r, dipoles: bool = False):
        """K (n, m) at r from unit charges at big_r and, with dipoles, dK/dR (n, m, 3)."""
        from scipy.special import erf, erfc

        r, big_r = np.atleast_2d(r), np.atleast_2d(big_r)
        kr, kq = r @ self._k.T, big_r @ self._k.T
        cr, sr, cq, sq = np.cos(kr) * self._fk, np.sin(kr) * self._fk, np.cos(kq), np.sin(kq)
        out = cr @ cq.T + sr @ sq.T - np.pi / (self.alpha**2 * self.volume)
        grad = None
        if dipoles:   # d/dR cos(k (r - R)) = k sin(k (r - R))
            grad = np.stack([(sr * self._k[:, x]) @ cq.T - (cr * self._k[:, x]) @ sq.T for x in range(3)], -1)
        a, g0 = self.alpha, 2.0 * self.alpha / np.sqrt(np.pi)

        def add(d, sel, own):
            """Real-space term of one lattice vector: erfc / d, or -erf / d for the copy that is treated exactly."""
            dist = np.linalg.norm(d, axis=-1)
            keep = dist < self.r_cut if not own else np.ones(dist.shape, dtype=bool)
            i, j = np.nonzero(keep)
            x = dist[i, j]
            safe = np.maximum(x, 1e-6)
            f = np.where(x > 1e-6, -erf(a * safe) / safe, -g0) if own else erfc(a * safe) / safe
            np.add.at(out, (i, sel[j]), f)
            if dipoles:
                df = np.where(x > 1e-6, (-g0 * np.exp(-(a * x)**2) - f) / safe, 0.0)
                np.add.at(grad, (i, sel[j]), -(df / safe)[:, None] * d[i, j])

        center = r.mean(axis=0)
        reach = np.linalg.norm(r - center, axis=1).max() + self.r_cut
        n = 1 + np.ceil(self.r_cut / np.linalg.norm(self.cell, axis=1)).astype(int)
        for s in np.stack(np.meshgrid(*[np.arange(-m, m + 1) for m in n], indexing="ij"), -1).reshape(-1, 3):
            shifted, own = big_r + s @ self.cell, not s.any()
            sel = np.arange(len(big_r)) if own else np.flatnonzero(np.linalg.norm(shifted - center, axis=1) < reach)
            if len(sel):
                add(r[:, None] - shifted[None, sel], sel, own)
        return (out, grad) if dipoles else out

    def bind(self, atom_coords, sites) -> "PeriodicImages":
        """Set up S and W for the solute's atoms and the solvent sites (one copy of the cell around the solute), Bohr."""
        from pyscf.dft import gen_grid

        atom_coords, sites = np.asarray(atom_coords, float), np.asarray(sites, float).reshape(-1, 3)
        center = 0.5 * (atom_coords.max(axis=0) + atom_coords.min(axis=0))
        r_in = np.linalg.norm(atom_coords - center, axis=1).max() + self.margin
        near = np.inf
        for s in np.stack(np.meshgrid(*[np.arange(-1, 2)] * 3, indexing="ij"), -1).reshape(-1, 3):
            if s.any():
                both = np.concatenate([sites, atom_coords]) + s @ self.cell
                near = min(near, np.linalg.norm(both - center, axis=1).min())
        if near < 1.1 * r_in:
            raise ValueError(f"cell too small: an image charge {near * BOHR:.1f} A from the solute's center, sphere "
                             f"around the solute {r_in * BOHR:.1f} A")
        r_out = self.ratio * r_in
        check = center + r_in * gen_grid.MakeAngularGrid(434)[:, :3]
        self.src = np.ascontiguousarray(center + r_out * gen_grid.MakeAngularGrid(302)[:, :3])
        coul = 1.0 / np.linalg.norm(check[:, None] - self.src[None], axis=-1)
        p = np.linalg.pinv(coul, rcond=1e-9)
        kq, kp = self.kernel(check, sites, dipoles=True)
        self.s_q = p @ kq
        self.s_p = np.tensordot(p, kp, axes=1).reshape(len(self.src), -1)
        w = p @ self.kernel(check, check) @ p.T
        self.w = 0.5 * (w + w.T)
        return self

    def solvent_charges(self, q, dip) -> np.ndarray:
        """Charges on self.src that stand for the images of the solvent's multipoles."""
        c = np.zeros(len(self.src))
        if q is not None:
            c += self.s_q @ np.asarray(q)
        if dip is not None:
            c += self.s_p @ np.asarray(dip).ravel()
        return c

    def field_at_sites(self, phi_src):
        """(phi (n,), grad phi (n, 3)) of the solute's images at the solvent sites; phi up to a constant."""
        return phi_src @ self.s_q, (phi_src @ self.s_p).reshape(-1, 3)
