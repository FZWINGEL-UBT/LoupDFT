"""A cell that is an exact repeat of a smaller one, calculated as the smaller one.

A supercell whose atoms are mapped onto themselves by translations t_1 .. t_n (fractions of its lattice
vectors) is n copies of a motif. Bloch's theorem then splits its calculation at a k-point into n independent
ones of the motif, at the k-points k + G for the supercell's reciprocal vectors G that are not reciprocal
vectors of the motif: the same plane waves, the same density, n times the energy of the motif, the same
forces on every copy of an atom and the same stress, at a fraction of the cost (dense algebra grows with
the cube of the atoms, the folded calculation with their number; a 216-atom silicon cell of 27 copies of a
distorted 8-atom motif: 30 to 58 times faster on the ninth review's measurement, 28 Nov 2026).

    f = folding.find(st)                      # None unless the cell repeats
    out = folding.calculate(st, params, **scf)    # energy, forces, stress of the cell as given

What must hold besides the positions: the electronic state has the translations too. Without a smearing
the motif fills its lowest bands at each k-point and the cell as given its lowest states altogether: the
same for an insulator; where bands of different k-points overlap, give a smearing (one Fermi level). Species carry the
starting moments and Hubbard parameters, so those follow the atoms; a state that breaks the translations
by itself (an antiferromagnet in a cell of like atoms, a charge order) is not found by folding and needs
the cell it lives in. k and -k are calculated once (time reversal: collinear, no spin-orbit coupling).

The folded calculation is the supercell's on the FFT grid `supercell_fft` (the motif's grid repeated): give
the supercell those dimensions to reproduce it digit for digit; its own default grid may be coarser.
"""
from math import gcd

import numpy as np

from .system import System, _empty_bands


def _translations(cell, frac, species, tol):
    """The pure translations (fractional, in [0, 1)) that map the atoms onto themselves, the zero one first."""
    n = len(frac)
    counts = np.bincount(species)
    rare = int(np.argmin(np.where(counts > 0, counts, n + 1)))
    anchors = np.flatnonzero(species == rare)
    a0 = anchors[0]

    def images(t, subset):
        """For atoms `subset` the atom their image under t falls on (-1: none)."""
        d = frac[subset, None, :] + t - frac[None, :, :]
        d -= np.round(d)
        dist = np.linalg.norm(d @ cell, axis=2)
        j = np.argmin(dist, axis=1)
        ok = (dist[np.arange(len(subset)), j] < tol) & (species[j] == species[subset])
        return np.where(ok, j, -1)

    probe = np.arange(min(n, 8))
    everyone = np.arange(n)
    found = [np.zeros(3)]
    for b in anchors[1:]:
        t = frac[b] - frac[a0]
        t -= np.floor(t)
        if (images(t, probe) < 0).any():
            continue
        j = images(t, everyone)
        if (j >= 0).all() and len(np.unique(j)) == n:
            found.append(t)
    return np.array(found)


def _lattice_basis(rows):
    """Three integer rows spanning the lattice the given integer rows generate (row reduction by Euclid)."""
    m = [list(map(int, r)) for r in rows]
    basis = []
    for col in range(3):
        live = [r for r in m if r[col] != 0]
        rest = [r for r in m if r[col] == 0]
        while len(live) > 1:
            live.sort(key=lambda r: abs(r[col]))
            p = live[0]
            reduced = []
            for r in live[1:]:
                q = r[col] // p[col]
                r = [x - q * y for x, y in zip(r, p)]
                (reduced if r[col] != 0 else rest).append(r)
            live = [p] + reduced
        if not live:
            raise ValueError("folding: the translations do not span the cell")
        basis.append(live[0])
        m = rest
    b = [np.array(r, dtype=np.int64) * (1 if r[i] > 0 else -1) for i, r in enumerate(basis)]
    # Hermite normal form: entries right of a pivot reduced by the rows below (a cell that is a plain
    # multiple of its motif then gets a diagonal matrix)
    for i in (1, 0):
        for j in range(i + 1, 3):
            b[i] = b[i] - (b[i][j] // b[j][j]) * b[j]
    return np.array(b, dtype=np.int64)


class Folding:
    """A cell as `copies` repeats of a motif. Attributes: motif (cell, species, atom_species, frac of the
    smaller cell), copies, supercell_matrix S (integer; cell = S @ motif cell), atom_map (for every atom of
    the cell the atom of the motif it is a copy of)."""

    def __init__(self, st, motif, copies, matrix, atom_map):
        self.st, self.motif, self.copies, self.supercell_matrix, self.atom_map = st, motif, copies, matrix, atom_map

    def kpoints(self, kpts=None, weights=None, kmesh=(1, 1, 1), kshift=(0, 0, 0)):
        """The motif's k-points for the cell's (an explicit list, or a Monkhorst-Pack mesh k = (i + shift/2)/n;
        default Gamma): fractional (nk, 3) and weights, k and -k merged."""
        if kpts is None:
            grid = np.array(np.meshgrid(*[np.arange(n) for n in kmesh], indexing="ij")).reshape(3, -1).T
            kpts = (grid + 0.5 * np.asarray(kshift)) / np.asarray(kmesh)
            weights = np.full(len(kpts), 1.0 / len(kpts))
        kpts = np.asarray(kpts, dtype=float).reshape(-1, 3)
        weights = np.asarray(weights, dtype=float)
        s_inv_t = np.linalg.inv(self.supercell_matrix).T
        # the cosets of the supercell's reciprocal lattice in the motif's: integer vectors j up to S's size
        span = int(np.abs(self.supercell_matrix).sum(axis=0).max())
        js = np.array(np.meshgrid(*[np.arange(span + 1)] * 3, indexing="ij")).reshape(3, -1).T
        folded = (js @ s_inv_t) % 1.0
        folded[folded > 1.0 - 1e-9] = 0.0
        _, first = np.unique(np.round(folded * 1e8).astype(np.int64), axis=0, return_index=True)
        cosets = js[np.sort(first)]
        if len(cosets) != self.copies:
            raise RuntimeError("folding: the reciprocal cosets do not match the number of copies")
        out = {}
        for k, w in zip(kpts, weights):
            for j in cosets:
                q = (k + j) @ s_inv_t
                q = q - np.round(q)
                q[np.abs(q) < 1e-12] = 0.0
                key = tuple(np.round(q * 1e9).astype(np.int64))
                minus = tuple(np.round(-(q - np.round(q)) * 1e9).astype(np.int64))
                minus = tuple(m if abs(m) != 500000000 else abs(m) for m in minus)
                key = tuple(m if abs(m) != 500000000 else abs(m) for m in key)
                if key in out:
                    out[key][1] += w / self.copies
                elif minus in out:
                    out[minus][1] += w / self.copies
                else:
                    out[key] = [q, w / self.copies]
        return np.array([v[0] for v in out.values()]), np.array([v[1] for v in out.values()])

    def unfold(self, energy=None, forces=None, stress=None):
        """Results of the motif as results of the cell: n times the energy, each atom its original's force,
        the stress as it is."""
        out = {}
        if energy is not None:
            out["energy"] = self.copies * energy
        if forces is not None:
            out["forces"] = np.asarray(forces)[self.atom_map]
        if stress is not None:
            out["stress"] = np.asarray(stress)
        return out


def motif_parameters(params, copies):
    """Convert cell totals in a private parameter dictionary to the repeating motif."""
    if params.get("nbands"):
        params["nbands"] = -(-int(params["nbands"]) // copies)
    if "empty_bands" in params:
        params["empty_bands"] = -(-_empty_bands(params["empty_bands"]) // copies)
    for name in ("tot_charge", "fixed_moment"):
        if name in params:
            params[name] /= copies
    for name in ("fft1", "fft2", "fft3"):
        params.pop(name, None)


def planar_source(params):
    """Charged cells, fixed gates and dielectrics have no cell stress."""
    return ("countercharge_z" in params or params.get("solvent_epsilon", 1) != 1
            or params.get("tot_charge", 0) != 0)


_EXTENSIVE_SLAB_KEYS = ("e_dipole", "dipole", "dipole_el", "dipole_ion", "dipole_jump_charge",
                         "e_countercharge", "e_solvation", "dipole_countercharge")
_INTENSIVE_SLAB_KEYS = (
    "dipole_field",
    "fermi",
    "v_vac_low",
    "v_vac_high",
    "work_function_low",
    "work_function_high",
    "dipole_emaxpos",
    "vacuum_slope",
    "countercharge_z",
    "countercharge_side",
    "electron_mu",
    "v_reference",
)


def find(st: dict, tol: float = 1e-8, in_plane_only: bool = False):
    """The Folding of a structure (cell, species, atom_species, frac), or None when no translation but the
    lattice's maps the atoms onto themselves (within tol, Bohr).

    When ``in_plane_only=True`` (for slabs with z-dipole correction, external z-field, or 2D Coulomb
    truncation), only pure translations with ``|t_z mod 1| < 1e-8`` are considered, guaranteeing that
    ``motif["cell"][2] == cell[2]`` (vacuum thickness and z-axis orientation remain intact).
    """
    cell = np.asarray(st["cell"], dtype=float).reshape(3, 3)
    frac = np.asarray(st["frac"], dtype=float).reshape(-1, 3)
    species = np.asarray(st["atom_species"], dtype=np.int64)
    frac = frac - np.floor(frac)
    trans = _translations(cell, frac, species, tol)
    if in_plane_only:
        tz = trans[:, 2] - np.round(trans[:, 2])
        tz_tol = max(1e-8, tol / max(float(np.linalg.norm(cell[2])), 1.0))
        trans = trans[np.abs(tz) < tz_tol].copy()
        trans[:, 2] = 0.0
    n = len(trans)
    if n == 1:
        return None
    # a group of n translations: n t is a lattice vector for each
    p = np.round(trans * n).astype(np.int64)
    if np.abs(trans * n - p).max() > 1e-6:
        return None
    basis = _lattice_basis(np.vstack([p, n * np.eye(3, dtype=np.int64)]))
    bf = basis / n  # rows: the motif's lattice vectors in the cell's fractional coordinates
    if abs(abs(np.linalg.det(bf)) * n - 1.0) > 1e-9:
        return None  # the translations found are not a group
    if np.linalg.det(bf) < 0:
        bf[2] = -bf[2]
    matrix = np.round(np.linalg.inv(bf)).astype(np.int64)
    motif_cell = bf @ cell
    fp = frac @ np.linalg.inv(bf)
    fp -= np.floor(fp + 1e-12)
    # one atom per orbit: the first of each
    atom_map = np.full(len(frac), -1, dtype=np.int64)
    keep = []
    for i in range(len(frac)):
        if atom_map[i] >= 0:
            continue
        d = fp - fp[i]
        d -= np.round(d)
        same = (np.linalg.norm(d @ motif_cell, axis=1) < 10 * tol) & (species == species[i])
        if same.sum() != n:
            return None
        atom_map[same] = len(keep)
        keep.append(i)
    motif = dict(cell=motif_cell, species=st["species"], atom_species=species[keep].astype(np.int32), frac=fp[keep])
    return Folding(st, motif, n, matrix, atom_map)


def calculate(st: dict, params: dict, derivatives: bool = True, tol: float = 1e-8, **scf) -> dict:
    """Energy (and forces, stress) of a structure, through its motif when it repeats.

    params: System's construction parameters for the structure as given (ecut, xc, kmesh, kshift, kpts,
    weights, nbands, nspin, ...; nbands and FFT dimensions count for the cell as given and are converted).
    When slab electrostatics is active (``dipole_correction``, nonzero ``dipole_eamp``, or
    ``coulomb_truncation="2d"``), only in-plane translations are folded (preserving ``a3``), extensive
    outputs (``energy``, ``e_dipole``, ``dipole``, ``dipole_el``, ``dipole_ion``, ``dipole_jump_charge``)
    are multiplied by ``copies``, and intensive outputs (``dipole_field``, ``fermi``, ``v_vac_*``,
    ``work_function_*``, ``dipole_emaxpos``, ``vacuum_slope``, ``v_elstat_planar``, ``rho_planar``)
    are kept unscaled.

    Returns energy, forces, stress of the cell as given, copies (1: calculated as it is), iterations,
    converged, and supercell_fft: the grid of the cell this calculation is exact for. With charge,
    a fixed gate or a dielectric the derivative output contains forces only, not stress.
    """
    p = dict(params)
    if "fixed_moment" in scf:
        p["fixed_moment"] = scf.pop("fixed_moment")
    slab_mode = (
        "countercharge_z" in params or params.get("solvent_epsilon", 1) != 1
        or bool(params.get("dipole_correction", False))
        or abs(float(params.get("dipole_eamp", 0.0))) > 0.0
        or str(params.get("coulomb_truncation", "none") or "none").lower() == "2d"
    )
    f = find(st, tol, in_plane_only=slab_mode)
    target = st
    if f is not None:
        kpts, weights = f.kpoints(p.pop("kpts", None), p.pop("weights", None), p.pop("kmesh", (1, 1, 1)),
                                  p.pop("kshift", (0, 0, 0)))
        p.pop("symmetry", None)
        p.update(kpts=kpts, weights=weights)
        motif_parameters(p, f.copies)
        target = f.motif
    with System(**p, **target) as s:
        r = s.scf(**scf)
        copies = 1 if f is None else f.copies
        out = dict(converged=r["converged"], iterations=r["iterations"], copies=copies,
                   energy=r["energy"], nk=s.nk, nelec=r["nelec"] * copies,
                   tot_charge=r["tot_charge"] * copies, magnetization=r["magnetization"] * copies)
        if slab_mode:
            for key in _EXTENSIVE_SLAB_KEYS:
                if key in r:
                    out[key] = r[key] * copies
            for key in _INTENSIVE_SLAB_KEYS:
                if key in r:
                    out[key] = r[key]
            pp = s.planar_potential()
            out["v_elstat_planar"] = pp["v_elstat"]
            out["rho_planar"] = pp["rho"]
        d = {}
        if derivatives:
            d = s.forces() if planar_source(p) else s.forces_and_stress()
        dims = np.array(s.fft_dims)
    if f is None:
        out.update({k: d[k] for k in ("forces", "stress") if k in d})
        out["supercell_fft"] = tuple(int(x) for x in dims)
        return out
    out.update(f.unfold(out["energy"], d.get("forces"), d.get("stress")))
    # the motif's grid repeated along the cell's axes, where the cell is a plain multiple of the motif
    m = f.supercell_matrix
    diagonal = np.count_nonzero(m - np.diag(np.diagonal(m))) == 0
    out["supercell_fft"] = tuple(int(x) for x in dims * np.diagonal(m)) if diagonal else None
    out["supercell_matrix"] = m
    return out
