"""Periodic box of a solute in any liquid: pure solvents, mixtures and salts, for the snapshot NMR workflow.

    parts = [Component.named("water"), *ion_pair("H3O", "ClO4", molar=0.1)]
    atoms, mol_ids = build_solvent_box(symbols, positions, parts, box_ang=31.0, seed=1)

Molecules start on a jittered lattice in random orientations and are pushed apart as rigid bodies until no two are
closer than a fraction of their van der Waals contact. That is a start for a relaxation and equilibration, not a liquid
structure. Volumes are additive: the solute and the ions displace solvent by their partial volumes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

AVOGADRO_A3 = 0.6022140857    # N_A * 1e-24
SOLUTE_PSV = 0.73             # cm^3 / g, proteins and peptides

# name: (ASE g2 geometry, density of the liquid at 298 K in g / cm^3, aliases)
LIQUIDS = {
    "water": ("H2O", 0.997, ("h2o", "d2o")),
    "acetonitrile": ("CH3CN", 0.777, ("mecn", "ch3cn", "cd3cn")),
    "chloroform": ("HCCl3", 1.479, ("chcl3", "cdcl3")),
    "dichloromethane": ("H2CCl2", 1.317, ("dcm", "ch2cl2", "cd2cl2")),
    "carbontetrachloride": ("CCl4", 1.584, ("ccl4",)),
    "methanol": ("CH3OH", 0.787, ("meoh", "ch3oh", "cd3od")),
    "ethanol": ("CH3CH2OH", 0.785, ("etoh",)),
    "acetone": ("CH3COCH3", 0.784, ("acetoned6",)),
    "dimethylsulfoxide": ("C2H6SO", 1.095, ("dmso", "dmsod6")),
    "benzene": ("C6H6", 0.874, ("c6h6", "c6d6")),
    "pyridine": ("C5H5N", 0.978, ()),
    "nitromethane": ("CH3NO2", 1.131, ("meno2",)),
}
_T = 1.0 / np.sqrt(3.0)
IONS = {   # formula: (symbols, positions in Angstrom, charge, partial molar volume in cm^3 / mol)
    "H3O": (["O", "H", "H", "H"], [[0.0, 0.0, 0.0], [0.93, 0.0, -0.30], [-0.465, 0.805, -0.30],
                                   [-0.465, -0.805, -0.30]], 1, 18.0),
    "ClO4": (["Cl", "O", "O", "O", "O"], [[0.0, 0.0, 0.0], [1.45 * _T, 1.45 * _T, 1.45 * _T],
                                          [1.45 * _T, -1.45 * _T, -1.45 * _T], [-1.45 * _T, 1.45 * _T, -1.45 * _T],
                                          [-1.45 * _T, -1.45 * _T, 1.45 * _T]], -1, 44.0),
    "Na": (["Na"], [[0.0, 0.0, 0.0]], 1, -1.0),
    "Cl": (["Cl"], [[0.0, 0.0, 0.0]], -1, 18.0),
}


def formula(symbols: Sequence[str]) -> str:
    """Hill formula: C, H, then alphabetical (without C: heavy elements by symbol, H first as in H3O)."""
    n = {e: list(symbols).count(e) for e in set(symbols)}
    order = [e for e in ("C", "H") if e in n and ("C" in n or e == "H")] + sorted(set(n) - {"C", "H"})
    return "".join(e + (str(n[e]) if n[e] > 1 else "") for e in dict.fromkeys(order))


@dataclass
class Component:
    """One kind of molecule. ``fraction``: mole fraction among the components without ``molar``; ``molar``: mol / l
    in the final box (rounded to whole molecules)."""

    symbols: List[str]
    positions: np.ndarray
    density: Optional[float] = None    # g / cm^3 of the pure liquid; needed without ``volume``
    fraction: float = 1.0
    molar: Optional[float] = None
    charge: int = 0
    volume: Optional[float] = None     # partial molar volume, cm^3 / mol
    name: str = field(default="")

    @classmethod
    def named(cls, name: str, **kw) -> "Component":
        key = "".join(c for c in name.lower() if c.isalnum())
        for liquid, (g2, rho, aliases) in LIQUIDS.items():
            if key == liquid or key in aliases:
                from ase.build import molecule
                m = molecule(g2)
                return cls(m.get_chemical_symbols(), m.get_positions(), **{"density": rho, "name": liquid, **kw})
        raise ValueError(f"no geometry for solvent {name!r}; known: {', '.join(LIQUIDS)}. Give "
                         "Component(symbols, positions, density=...)")

    @property
    def mass(self) -> float:
        from ase.data import atomic_masses, atomic_numbers
        return float(sum(atomic_masses[atomic_numbers[s]] for s in self.symbols))

    @property
    def molecule_volume(self) -> float:
        """Angstrom^3 per molecule."""
        if self.volume is None and self.density is None:
            raise ValueError(f"component {self.name or formula(self.symbols)}: give density or volume")
        return (self.mass / self.density if self.volume is None else self.volume) / AVOGADRO_A3


def ion_pair(cation: str, anion: str, molar: float) -> List[Component]:
    """Two components of a salt or strong acid at a concentration in mol / l, e.g. ion_pair("H3O", "ClO4", 0.1)."""
    out = []
    for k in (cation, anion):
        if k not in IONS:
            raise ValueError(f"unknown ion {k!r}; known: {', '.join(IONS)}")
        s, x, q, v = IONS[k]
        out.append(Component(list(s), np.array(x), molar=molar, charge=q, volume=v, name=k))
    n = [out[1].charge, -out[0].charge]
    g = np.gcd(*np.abs(n))
    for c, k in zip(out, n):
        c.molar = molar * abs(k) / g
    return out


def _separate(x, mol, radius, fixed, box, scale, steps):
    """Push rigid molecules apart until r_ij > scale (R_i + R_j); returns the positions and the worst ratio."""
    from scipy.spatial import cKDTree

    n = mol.max() + 1
    count = np.bincount(mol, minlength=n)
    cut = 2.0 * scale * radius.max()
    for step in range(steps + 1):
        pairs = cKDTree(x % box, boxsize=box).query_pairs(cut, output_type="ndarray")
        pairs = pairs[mol[pairs[:, 0]] != mol[pairs[:, 1]]]
        d = x[pairs[:, 0]] - x[pairs[:, 1]]
        d -= box * np.round(d / box)
        r = np.maximum(np.linalg.norm(d, axis=1), 1e-3)
        want = scale * (radius[pairs[:, 0]] + radius[pairs[:, 1]])
        ratio = float((r / want).min()) if len(r) else 1.0
        if ratio > 0.98 or step == steps:
            return x, ratio * scale
        f = 0.5 * np.maximum(want - r, 0.0)[:, None] * d / r[:, None]
        push = np.zeros_like(x)
        np.add.at(push, pairs[:, 0], f)
        np.add.at(push, pairs[:, 1], -f)
        com = np.stack([np.bincount(mol, x[:, k], n) for k in range(3)], 1) / count[:, None]
        rel = x - com[mol]
        shift = np.stack([np.bincount(mol, push[:, k], n) for k in range(3)], 1)
        turn = np.cross(rel, push)
        turn = np.stack([np.bincount(mol, turn[:, k], n) for k in range(3)], 1)
        turn /= np.maximum(np.bincount(mol, (rel**2).sum(1), n), 1.0)[:, None]
        shift *= np.minimum(1.0, 0.4 / np.maximum(np.linalg.norm(shift, axis=1), 1e-12))[:, None]
        turn *= np.minimum(1.0, 0.3 / np.maximum(np.linalg.norm(turn, axis=1), 1e-12))[:, None]
        shift[fixed], turn[fixed] = 0.0, 0.0
        ang = np.linalg.norm(turn, axis=1)
        axis = (turn / np.maximum(ang, 1e-12)[:, None])[mol]
        c, s = np.cos(ang)[mol][:, None], np.sin(ang)[mol][:, None]
        rel = rel * c + np.cross(axis, rel) * s + axis * np.sum(axis * rel, axis=1)[:, None] * (1.0 - c)
        x = com[mol] + shift[mol] + rel


def build_solvent_box(symbols, positions, components: Sequence[Component], box_ang: float, *, charge: int = 0,
                      seed: int = 1, contact: float = 0.72):
    """(ase.Atoms, mol_ids) of the solute (molecule 0, centered) in a cubic box of about ``box_ang``.

    The number of molecules follows from the volumes; the edge is then set so that the density is exact. The box must
    be neutral with the solute's ``charge``. contact: smallest allowed distance over the sum of van der Waals radii."""
    from ase import Atoms
    from ase.data import atomic_masses, atomic_numbers, vdw_radii

    rng = np.random.default_rng(seed)
    comps = list(components)
    sol = np.asarray(positions, float)
    v_sol = SOLUTE_PSV * sum(atomic_masses[atomic_numbers[s]] for s in symbols) / AVOGADRO_A3
    free = box_ang**3 - v_sol
    count = [None if c.molar is None else int(round(c.molar * 1e-3 * AVOGADRO_A3 * box_ang**3)) for c in comps]
    for c, k in zip(comps, count):
        if k == 0:
            raise ValueError(f"{c.molar} mol/l of {c.name or formula(c.symbols)} is less than one molecule in a "
                             f"{box_ang} A box; use at least {(1e3 / (c.molar * AVOGADRO_A3))**(1 / 3):.0f} A")
    free -= sum(k * c.molecule_volume for c, k in zip(comps, count) if k)
    liquid = [c for c in comps if c.molar is None]
    if not liquid:
        raise ValueError("at least one component without molar (the solvent) is needed")
    per = sum(c.fraction * c.molecule_volume for c in liquid)
    count = [int(round(free / per * c.fraction)) if k is None else k for c, k in zip(comps, count)]
    total = charge + sum(k * c.charge for c, k in zip(comps, count))
    if total:
        raise ValueError(f"the box has net charge {total:+d}; add counter-ions")
    edge = (v_sol + sum(k * c.molecule_volume for c, k in zip(comps, count))) ** (1.0 / 3.0)

    kinds = rng.permutation(np.repeat(np.arange(len(comps)), count))
    x_sol = sol - 0.5 * (sol.max(0) + sol.min(0)) + 0.5 * edge
    side = int(np.ceil((len(kinds) * edge**3 / (edge**3 - v_sol)) ** (1.0 / 3.0)))
    while True:
        cells = (np.stack(np.meshgrid(*[np.arange(side)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5) * edge / side
        gap = cells[:, None] - x_sol[None]
        gap = np.linalg.norm(gap - edge * np.round(gap / edge), axis=-1).min(axis=1)
        cells = cells[gap > 2.2]
        if len(cells) >= len(kinds):
            break
        side += 1
    # The spare cells are vacancies anywhere in the box (not next to the solute, which would leave an empty shell).
    cells = cells[rng.permutation(len(cells))[:len(kinds)]]
    sym, pos, mol = list(symbols), [x_sol], [0] * len(symbols)
    for m, (k, at) in enumerate(zip(kinds, cells), 1):
        c = comps[k]
        q, r = np.linalg.qr(rng.normal(size=(3, 3)))
        q *= np.sign(np.diag(r))
        q[:, 0] *= np.sign(np.linalg.det(q))
        p = np.asarray(c.positions, float)
        pos.append((p - p.mean(0)) @ q.T + at)
        sym += list(c.symbols)
        mol += [m] * len(c.symbols)
    x, mol = np.vstack(pos), np.array(mol)
    radius = np.array([vdw_radii[atomic_numbers[s]] if np.isfinite(vdw_radii[atomic_numbers[s]]) else 2.0
                       for s in sym])
    x, worst = _separate(x, mol, radius, np.array([0]), edge, contact, 2000)
    if worst < 0.85 * contact:
        raise RuntimeError(f"packing failed: closest contact {worst:.2f} of the van der Waals distance")
    atoms = Atoms(symbols=sym, positions=x, cell=np.eye(3) * edge, pbc=True)
    atoms.arrays["mol_id"] = mol.astype(np.int32)
    return atoms, mol


def solvent_charges(components: Sequence[Component]) -> Dict[str, int]:
    """{formula: net charge} of the ions, for ``SnapshotNMRConfig.solvent_charges``."""
    return {formula(c.symbols): c.charge for c in components if c.charge}


def reassign_protons(symbols, positions, cell, mol_ids, n_solute: int) -> np.ndarray:
    """Molecule ids of one frame after proton transfers in the solvent: every solvent H joins the molecule of its
    nearest solvent atom other than H. The solute (the first ``n_solute`` atoms) keeps its protons."""
    from scipy.spatial import cKDTree

    sym, x, mol = np.asarray(symbols), np.asarray(positions, float), np.array(mol_ids)
    box = np.diag(np.asarray(cell, float)) if np.ndim(cell) == 2 else np.asarray(cell, float)
    solvent = np.arange(len(sym)) >= n_solute
    heavy, h = np.flatnonzero(solvent & (sym != "H")), np.flatnonzero(solvent & (sym == "H"))
    _, k = cKDTree(x[heavy] % box, boxsize=box).query(x[h] % box)
    mol[h] = mol[heavy[k]]
    return mol


def broken_molecules(symbols, positions, cell, mol_ids, expected: Sequence[str], stretch: float = 1.35) -> int:
    """Molecules (solute excluded) whose formula is not in ``expected`` or that are not held together by bonds shorter
    than stretch x the sum of covalent radii."""
    from ase.data import atomic_numbers, covalent_radii
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    sym, x, mol = np.asarray(symbols), np.asarray(positions, float), np.asarray(mol_ids)
    box = np.diag(np.asarray(cell, float)) if np.ndim(cell) == 2 else np.asarray(cell, float)
    bad = 0
    for m in np.unique(mol[mol != mol[0]]):
        at = np.flatnonzero(mol == m)
        r = np.array([covalent_radii[atomic_numbers[s]] for s in sym[at]])
        d = x[at][:, None] - x[at][None]
        d = np.linalg.norm(d - box * np.round(d / box), axis=-1)
        n, _ = connected_components(coo_matrix(d < stretch * (r[:, None] + r[None])), directed=False)
        bad += int(n != 1 or formula(sym[at]) not in expected)
    return bad
