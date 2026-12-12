"""Self-built benchmark geometries and solvent presets for solvated LoupDFT + LoupMD NMR.

All geometries are constructed analytically or from standard equilibrium internal
coordinates (zero Materials Project CIFs or proprietary third-party datasets).
Coordinates are in Angstrom; ``spin`` follows PySCF's ``2*S = n_alpha - n_beta``
convention (0 = closed-shell singlet, 1 = doublet S=1/2, 2 = triplet S=1).

Solvent dielectric constants, refractive indices, and SMD descriptors follow
Marenich, Cramer, and Truhlar, J. Phys. Chem. B 113, 6378 (2009); volume
magnetic susceptibilities follow Live and Chan, Anal. Chem. 42, 791 (1970) and
standard CRC / Hoffman NMR compilations.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class MoleculeSpec:
    """Immutable specification of a benchmark molecule or microsolvated cluster."""

    name: str
    formula: str
    symbols: Tuple[str, ...]
    positions: Tuple[Tuple[float, float, float], ...]  # Angstrom
    charge: int = 0
    spin: int = 0  # PySCF convention: 2*S = n_alpha - n_beta
    category: str = "closed"  # "closed", "cluster", "open", "open_cluster"
    description: str = ""
    solute_indices: Tuple[int, ...] = ()
    mol_ids: Tuple[int, ...] = ()
    probe_atoms: Tuple[int, ...] = ()
    reference_solvent: str = "water"

    @property
    def natm(self) -> int:
        return len(self.symbols)

    @property
    def is_open_shell(self) -> bool:
        return self.spin != 0

    def coords_ang(self) -> np.ndarray:
        return np.asarray(self.positions, dtype=np.float64)

    def to_pyscf_atom(self) -> List[Tuple[str, Tuple[float, float, float]]]:
        return [(s, p) for s, p in zip(self.symbols, self.positions)]

    def to_xyz(self) -> str:
        lines = [str(self.natm), f"{self.name} {self.formula} charge={self.charge} spin={self.spin}"]
        for s, (x, y, z) in zip(self.symbols, self.positions):
            lines.append(f"{s:2s} {x:14.8f} {y:14.8f} {z:14.8f}")
        return "\n".join(lines) + "\n"

    def to_ase(self, cell: Optional[np.ndarray] = None, pbc: bool = False):
        """Return an ASE ``Atoms`` instance (lazy ASE import)."""
        from ase import Atoms

        atoms = Atoms(symbols=list(self.symbols), positions=self.coords_ang())
        if cell is not None:
            atoms.set_cell(np.asarray(cell, dtype=np.float64))
            atoms.set_pbc(bool(pbc))
        atoms.info["name"] = self.name
        atoms.info["charge"] = self.charge
        atoms.info["spin"] = self.spin
        atoms.info["spin_multiplicity"] = self.spin + 1
        if self.mol_ids:
            atoms.arrays["mol_id"] = np.asarray(self.mol_ids, dtype=np.int32)
        return atoms

    def build_pyscf_mol(self, basis: str = "pcSseg-2", atom_indices: Optional[Sequence[int]] = None,
                        charge: Optional[int] = None, spin: Optional[int] = None,
                        shift_bohr: Optional[Sequence[float]] = None):
        """Build a PySCF ``Mole`` (optionally restricted to ``atom_indices`` or shifted by ``shift_bohr``)."""
        from pyscf import gto

        BOHR_TO_ANG = 0.529177210903
        if atom_indices is None:
            syms = list(self.symbols)
            pos = self.coords_ang()
        else:
            idx = list(atom_indices)
            syms = [self.symbols[i] for i in idx]
            pos = self.coords_ang()[idx]
        if shift_bohr is not None:
            pos = pos + np.asarray(shift_bohr, dtype=np.float64).reshape(1, 3) * BOHR_TO_ANG

        def _load_basis(el: str):
            try:
                return gto.basis.load(basis, el)
            except Exception:
                import basis_set_exchange as bse
                return gto.load(bse.get_basis(basis, elements=[el], fmt="nwchem"), el)

        def _load_ecp(el: str):
            try:
                return gto.basis.load_ecp(basis, el)
            except Exception:
                try:
                    import basis_set_exchange as bse
                    return gto.basis.parse_ecp(bse.get_basis(basis, elements=[el], fmt="nwchem"), el)
                except Exception:
                    return []

        els = sorted(set(syms))
        ecp = {el: e for el in els if (e := _load_ecp(el))}
        return gto.M(
            atom=[(s, tuple(float(v) for v in p)) for s, p in zip(syms, pos)],
            basis={el: _load_basis(el) for el in els},
            ecp=ecp,
            charge=self.charge if charge is None else int(charge),
            spin=self.spin if spin is None else int(spin),
            unit="Angstrom",
            verbose=0,
        )


@dataclass(frozen=True)
class SolventPreset:
    """Continuum, BMS, and classical reference parameters for common NMR solvents."""

    name: str
    aliases: Tuple[str, ...]
    eps: float
    eps_inf: float
    n_refract: float
    alpha: float
    beta: float
    gamma: float
    phi: float
    psi: float
    chi_v_si_1e6: float  # chi_v^SI * 1e6 (Live & Chan 1970: negative for diamagnetic solvents)
    density_g_cm3: float
    molar_mass: float
    formula: str
    point_charges: Tuple[Tuple[str, float], ...]
    isotropic_alpha_bohr3: Tuple[Tuple[str, float], ...]


# =============================================================================
# Solvent Presets (Marenich et al. 2009 JPCB 113, 6378; Live & Chan 1970)
# =============================================================================

SOLVENT_PRESETS: Dict[str, SolventPreset] = {
    "water": SolventPreset(
        name="water",
        aliases=("h2o", "d2o"),
        eps=78.3553,
        eps_inf=1.7778,
        n_refract=1.3333,
        alpha=0.82,
        beta=0.35,
        gamma=103.62,
        phi=0.0,
        psi=0.0,
        chi_v_si_1e6=-9.032,
        density_g_cm3=0.997,
        molar_mass=18.015,
        formula="H2O",
        # TIP3P / OPC-like reference charges (O, H, H) & Thole atomic polarizabilities (Bohr^3)
        point_charges=(("O", -0.834), ("H", 0.417), ("H", 0.417)),
        isotropic_alpha_bohr3=(("O", 5.7494), ("H", 2.7927), ("H", 2.7927)),
    ),
    "dmso": SolventPreset(
        name="dmso",
        aliases=("dimethylsulfoxide", "dmso-d6"),
        eps=46.826,
        eps_inf=2.1874,
        n_refract=1.4790,
        alpha=0.0,
        beta=0.88,
        gamma=61.78,
        phi=0.0,
        psi=0.0,
        chi_v_si_1e6=-7.65,
        density_g_cm3=1.100,
        molar_mass=78.13,
        formula="C2H6OS",
        point_charges=(("S", 0.139), ("O", -0.459), ("C", 0.160), ("C", 0.160)),
        isotropic_alpha_bohr3=(("S", 19.6), ("O", 5.75), ("C", 8.78), ("H", 2.79)),
    ),
    "cdcl3": SolventPreset(
        name="cdcl3",
        aliases=("chloroform", "chcl3"),
        eps=4.7113,
        eps_inf=2.0906,
        n_refract=1.4459,
        alpha=0.15,
        beta=0.02,
        gamma=38.39,
        phi=0.0,
        psi=0.75,
        chi_v_si_1e6=-9.29,
        density_g_cm3=1.489,
        molar_mass=119.38,
        formula="CHCl3",
        point_charges=(("C", 0.179), ("H", 0.082), ("Cl", -0.087), ("Cl", -0.087), ("Cl", -0.087)),
        isotropic_alpha_bohr3=(("C", 8.78), ("H", 2.79), ("Cl", 14.7), ("Cl", 14.7), ("Cl", 14.7)),
    ),
    "toluene": SolventPreset(
        name="toluene",
        aliases=("c7h8", "tol-d8"),
        eps=2.3741,
        eps_inf=2.2407,
        n_refract=1.4969,
        alpha=0.0,
        beta=0.14,
        gamma=40.20,
        phi=0.8571,
        psi=0.0,
        chi_v_si_1e6=-7.83,
        density_g_cm3=0.867,
        molar_mass=92.14,
        formula="C7H8",
        point_charges=(("C", -0.115), ("H", 0.115)),
        isotropic_alpha_bohr3=(("C", 9.6), ("H", 2.79)),
    ),
    "mecn": SolventPreset(
        name="mecn",
        aliases=("acetonitrile", "ch3cn", "cd3cn"),
        eps=35.688,
        eps_inf=1.8069,
        n_refract=1.3442,
        alpha=0.07,
        beta=0.32,
        gamma=41.25,
        phi=0.0,
        psi=0.0,
        chi_v_si_1e6=-6.71,
        density_g_cm3=0.786,
        molar_mass=41.05,
        formula="C2H3N",
        point_charges=(("C", -0.08), ("C", 0.46), ("N", -0.56), ("H", 0.06), ("H", 0.06), ("H", 0.06)),
        isotropic_alpha_bohr3=(("C", 8.78), ("N", 7.4), ("H", 2.79)),
    ),
}


def get_solvent(name: str) -> SolventPreset:
    """Resolve a solvent preset by canonical name or alias (case-insensitive)."""
    key = name.strip().lower()
    if key in SOLVENT_PRESETS:
        return SOLVENT_PRESETS[key]
    for preset in SOLVENT_PRESETS.values():
        if key in preset.aliases:
            return preset
    raise KeyError(f"Unknown solvent preset {name!r}; available: {sorted(SOLVENT_PRESETS)}")


# =============================================================================
# Analytical Geometry Builders (Clean, Deterministic, Clash-Free Coordinates)
# =============================================================================

def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("Cannot normalize near-zero vector")
    return v / n


def _orthonormal_frame(axis: np.ndarray, ref: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return right-handed orthonormal frame (e1, e2, e3) with e3 along ``axis``."""
    e3 = _unit(axis)
    if ref is None:
        ref = np.array([1.0, 0.0, 0.0]) if abs(e3[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    e1 = ref - float(np.dot(ref, e3)) * e3
    if np.linalg.norm(e1) < 1e-8:
        ref = np.array([0.0, 0.0, 1.0]) if abs(e3[2]) < 0.8 else np.array([0.0, 1.0, 0.0])
        e1 = ref - float(np.dot(ref, e3)) * e3
    e1 = _unit(e1)
    e2 = np.cross(e3, e1)
    return e1, e2, e3


def _place_methyl(c_pos: np.ndarray, bond_dir: np.ndarray, r_ch: float = 1.093,
                  ref: Optional[np.ndarray] = None, phase_deg: float = 0.0) -> List[Tuple[float, float, float]]:
    """Place 3 tetrahedral hydrogens around carbon ``c_pos`` with C-X along ``bond_dir``."""
    # Tetrahedral angle: cos(109.4712 deg) = -1/3; H points opposite to bond_dir (+1/3 along -bond_dir)
    e1, e2, e3 = _orthonormal_frame(bond_dir, ref=ref)
    sin_t = math.sqrt(8.0 / 9.0)
    cos_t = 1.0 / 3.0
    out = []
    for k in range(3):
        phi = math.radians(phase_deg + 120.0 * k)
        d = cos_t * e3 + sin_t * (math.cos(phi) * e1 + math.sin(phi) * e2)
        p = c_pos + r_ch * d
        out.append((float(p[0]), float(p[1]), float(p[2])))
    return out


def _place_water_hbond(acceptor: np.ndarray, direction: np.ndarray, r_hb: float = 1.90,
                       r_oh: float = 0.960, angle_deg: float = 104.5,
                       free_h_ref: Optional[np.ndarray] = None) -> Tuple[List[str], List[Tuple[float, float, float]]]:
    """Place an H2O molecule donating an H-bond to ``acceptor`` along ``direction`` (acceptor -> H -> O)."""
    u = _unit(direction)
    h1 = acceptor + r_hb * u
    o = h1 + r_oh * u
    e1, _, _ = _orthonormal_frame(u, ref=free_h_ref)
    # O-H1 points along -u; O-H2 is rotated by angle_deg from -u toward +e1
    ang = math.radians(angle_deg)
    d_h2 = -math.cos(ang) * u + math.sin(ang) * e1
    h2 = o + r_oh * d_h2
    return (
        ["O", "H", "H"],
        [tuple(float(v) for v in o), tuple(float(v) for v in h1), tuple(float(v) for v in h2)],
    )


def _place_water_acceptor(donor_h: np.ndarray, direction: np.ndarray, r_hb: float = 1.90,
                          r_oh: float = 0.960, angle_deg: float = 104.5,
                          plane_ref: Optional[np.ndarray] = None) -> Tuple[List[str], List[Tuple[float, float, float]]]:
    """Place an H2O molecule accepting an H-bond from ``donor_h`` along ``direction`` (donor_h -> O)."""
    u = _unit(direction)
    o = donor_h + r_hb * u
    e1, _, _ = _orthonormal_frame(u, ref=plane_ref)
    half = math.radians(0.5 * angle_deg)
    # Bisector of H-O-H points away from donor (+u)
    h1 = o + r_oh * (math.cos(half) * u + math.sin(half) * e1)
    h2 = o + r_oh * (math.cos(half) * u - math.sin(half) * e1)
    return (
        ["O", "H", "H"],
        [tuple(float(v) for v in o), tuple(float(v) for v in h1), tuple(float(v) for v in h2)],
    )


def _build_tms() -> MoleculeSpec:
    """Exact Td Tetramethylsilane Si(CH3)4 (r_SiC = 1.875 A, r_CH = 1.093 A, staggered)."""
    r_sic = 1.875
    tet = np.array([
        [1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ], dtype=np.float64) / math.sqrt(3.0)
    syms: List[str] = ["Si"]
    pos: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
    for i, u in enumerate(tet):
        c = r_sic * u
        syms.append("C")
        pos.append((float(c[0]), float(c[1]), float(c[2])))
    # Staggered methyl hydrogens pointing away from the other 3 Si-C bonds
    for i, u in enumerate(tet):
        c = r_sic * u
        other = tet[(i + 1) % 4]
        hs = _place_methyl(c, u, r_ch=1.093, ref=-other, phase_deg=0.0)
        syms.extend(["H", "H", "H"])
        pos.extend(hs)
    return MoleculeSpec(
        name="tms",
        formula="C4H12Si",
        symbols=tuple(syms),
        positions=tuple(pos),
        charge=0,
        spin=0,
        category="closed",
        description="Tetramethylsilane internal 1H/13C/29Si NMR reference (exact Td symmetry)",
        solute_indices=tuple(range(len(syms))),
        mol_ids=tuple([0] * len(syms)),
        probe_atoms=(0, 1, 5),
        reference_solvent="cdcl3",
    )


def _build_acetate() -> MoleculeSpec:
    """Acetate anion CH3COO- (charge=-1, spin=0) — diffuse-basis spill-out stress test."""
    r_cc = 1.540
    r_co = 1.258
    ang_cco = math.radians(116.5)
    c_me = np.array([-r_cc, 0.0, 0.0])
    c_co = np.array([0.0, 0.0, 0.0])
    o1 = np.array([r_co * math.cos(math.pi - ang_cco), r_co * math.sin(math.pi - ang_cco), 0.0])
    o2 = np.array([r_co * math.cos(math.pi - ang_cco), -r_co * math.sin(math.pi - ang_cco), 0.0])
    hs = _place_methyl(c_me, np.array([-1.0, 0.0, 0.0]), r_ch=1.093, ref=np.array([0.0, 0.0, 1.0]), phase_deg=0.0)
    syms = ("C", "C", "O", "O", "H", "H", "H")
    pos = (
        tuple(float(v) for v in c_co),
        tuple(float(v) for v in c_me),
        tuple(float(v) for v in o1),
        tuple(float(v) for v in o2),
        hs[0], hs[1], hs[2],
    )
    return MoleculeSpec(
        name="acetate",
        formula="C2H3O2-",
        symbols=syms,
        positions=pos,
        charge=-1,
        spin=0,
        category="closed",
        description="Acetate anion (charge -1) for diffuse-basis spill-out and anionic 13C/17O solvation tests",
        solute_indices=tuple(range(len(syms))),
        mol_ids=tuple([0] * len(syms)),
        probe_atoms=(0, 1, 2, 3),
        reference_solvent="water",
    )


def _build_glycine_zwitterion() -> MoleculeSpec:
    """Glycine zwitterion +H3N-CH2-COO- (charge=0, spin=0) — strong mutual polarization test."""
    # Equilibrium aqueous-phase zwitterion geometry (Cs symmetry, intramolecular N-H...O oriented)
    c_ca = np.array([0.000000, 0.000000, 0.000000])
    c_co = np.array([1.545000, 0.000000, 0.000000])
    n_am = np.array([-0.525000, 1.385000, 0.000000])
    # Carboxylate oxygens in xy-plane (O1 pointing toward -NH3+ side, O2 away)
    r_co = 1.255
    o1 = c_co + np.array([r_co * math.cos(math.radians(63.0)), r_co * math.sin(math.radians(63.0)), 0.0])
    o2 = c_co + np.array([r_co * math.cos(math.radians(63.0)), -r_co * math.sin(math.radians(63.0)), 0.0])
    # Two CH2 hydrogens symmetric in +/-z
    ca_bis = _unit(-(c_co - c_ca) / np.linalg.norm(c_co - c_ca) - (n_am - c_ca) / np.linalg.norm(n_am - c_ca))
    h_ca1 = c_ca + 1.092 * (math.cos(math.radians(54.5)) * ca_bis + math.sin(math.radians(54.5)) * np.array([0.0, 0.0, 1.0]))
    h_ca2 = c_ca + 1.092 * (math.cos(math.radians(54.5)) * ca_bis - math.sin(math.radians(54.5)) * np.array([0.0, 0.0, 1.0]))
    # Three NH3+ hydrogens (one pointing in xy plane toward O1, two out of plane)
    n_dir = _unit(n_am - c_ca)
    nh_pts = _place_methyl(n_am, n_dir, r_ch=1.028, ref=o1 - n_am, phase_deg=0.0)
    syms = ("C", "C", "N", "O", "O", "H", "H", "H", "H", "H")
    pos = (
        tuple(float(v) for v in c_ca),
        tuple(float(v) for v in c_co),
        tuple(float(v) for v in n_am),
        tuple(float(v) for v in o1),
        tuple(float(v) for v in o2),
        tuple(float(v) for v in h_ca1),
        tuple(float(v) for v in h_ca2),
        nh_pts[0], nh_pts[1], nh_pts[2],
    )
    return MoleculeSpec(
        name="glycine_zwitterion",
        formula="C2H5NO2",
        symbols=syms,
        positions=pos,
        charge=0,
        spin=0,
        category="closed",
        description="Glycine zwitterion (+H3N-CH2-COO-, dipole ~14 D) — strong mutual polarization benchmark",
        solute_indices=tuple(range(len(syms))),
        mol_ids=tuple([0] * len(syms)),
        probe_atoms=(0, 1, 2, 3, 4),
        reference_solvent="water",
    )


def _build_acetone() -> MoleculeSpec:
    """Acetone (CH3)2C=O (C2v symmetry) — classic 13C=O and 17O solvatochromic NMR shift benchmark."""
    r_co = 1.215
    r_cc = 1.512
    half_ccc = math.radians(58.3)
    c0 = np.array([0.0, 0.0, 0.0])
    o0 = np.array([0.0, r_co, 0.0])
    c1 = np.array([r_cc * math.sin(half_ccc), -r_cc * math.cos(half_ccc), 0.0])
    c2 = np.array([-r_cc * math.sin(half_ccc), -r_cc * math.cos(half_ccc), 0.0])
    # Eclipsed C-H with C=O (C2v equilibrium conformation of acetone)
    h1 = _place_methyl(c1, _unit(c1 - c0), r_ch=1.092, ref=np.array([0.0, 1.0, 0.0]), phase_deg=0.0)
    h2 = _place_methyl(c2, _unit(c2 - c0), r_ch=1.092, ref=np.array([0.0, 1.0, 0.0]), phase_deg=0.0)
    syms = ("C", "O", "C", "C", "H", "H", "H", "H", "H", "H")
    pos = (
        tuple(float(v) for v in c0),
        tuple(float(v) for v in o0),
        tuple(float(v) for v in c1),
        tuple(float(v) for v in c2),
        h1[0], h1[1], h1[2], h2[0], h2[1], h2[2],
    )
    return MoleculeSpec(
        name="acetone",
        formula="C3H6O",
        symbols=syms,
        positions=pos,
        charge=0,
        spin=0,
        category="closed",
        description="Acetone (C2v) — benchmark for 13C=O (~8 ppm) and 17O (~45 ppm) aqueous solvatochromic shifts",
        solute_indices=tuple(range(len(syms))),
        mol_ids=tuple([0] * len(syms)),
        probe_atoms=(0, 1, 2),
        reference_solvent="water",
    )


def _build_pyridine() -> MoleculeSpec:
    """Pyridine C5H5N (C2v planar) — classic 15N H-bond NMR shielding benchmark."""
    # Experimental microwave geometry (Bak et al. / Sorensen et al., C2v in xy-plane, N on +y)
    n1 = np.array([0.000000, 1.378000, 0.000000])
    c2 = np.array([1.142000, 0.719000, 0.000000])
    c6 = np.array([-1.142000, 0.719000, 0.000000])
    c3 = np.array([1.196000, -0.674000, 0.000000])
    c5 = np.array([-1.196000, -0.674000, 0.000000])
    c4 = np.array([0.000000, -1.387000, 0.000000])
    h2 = c2 + 1.086 * _unit(np.array([0.916, 0.401, 0.0]))
    h6 = c6 + 1.086 * _unit(np.array([-0.916, 0.401, 0.0]))
    h3 = c3 + 1.084 * _unit(np.array([0.875, -0.484, 0.0]))
    h5 = c5 + 1.084 * _unit(np.array([-0.875, -0.484, 0.0]))
    h4 = c4 + np.array([0.0, -1.084, 0.0])
    syms = ("N", "C", "C", "C", "C", "C", "H", "H", "H", "H", "H")
    pos = tuple(tuple(float(v) for v in p) for p in (n1, c2, c3, c4, c5, c6, h2, h3, h4, h5, h6))
    return MoleculeSpec(
        name="pyridine",
        formula="C5H5N",
        symbols=syms,
        positions=pos,
        charge=0,
        spin=0,
        category="closed",
        description="Pyridine (C2v) — benchmark for 15N hydrogen-bonding shielding shift (~20-30 ppm in water)",
        solute_indices=tuple(range(len(syms))),
        mol_ids=tuple([0] * len(syms)),
        probe_atoms=(0, 1, 2, 3),
        reference_solvent="water",
    )


def _build_benzene() -> MoleculeSpec:
    """Benzene C6H6 (exact D6h symmetry, r_CC = 1.394 A, r_CH = 1.086 A) — ASIS / low-eps test."""
    r_cc = 1.394
    r_ch = 1.086
    syms: List[str] = []
    pos: List[Tuple[float, float, float]] = []
    for k in range(6):
        th = math.radians(60.0 * k)
        syms.append("C")
        pos.append((r_cc * math.cos(th), r_cc * math.sin(th), 0.0))
    for k in range(6):
        th = math.radians(60.0 * k)
        syms.append("H")
        pos.append(((r_cc + r_ch) * math.cos(th), (r_cc + r_ch) * math.sin(th), 0.0))
    return MoleculeSpec(
        name="benzene",
        formula="C6H6",
        symbols=tuple(syms),
        positions=tuple(pos),
        charge=0,
        spin=0,
        category="closed",
        description="Benzene (D6h) — low-dielectric CDCl3 vs toluene IEF-PCM / ASIS ring-current test",
        solute_indices=tuple(range(len(syms))),
        mol_ids=tuple([0] * len(syms)),
        probe_atoms=(0, 6),
        reference_solvent="cdcl3",
    )


def _build_caffeine() -> MoleculeSpec:
    """Caffeine C8H10N4O2 (24 atoms, standard planar purine-dione + 3 methyls)."""
    # Standard planar xanthine core in xy-plane with equilibrium bond lengths
    n1 = np.array([-1.320, 0.562, 0.0])
    c2 = np.array([-1.280, -0.822, 0.0])
    n3 = np.array([-0.056, -1.422, 0.0])
    c4 = np.array([1.073, -0.663, 0.0])
    c5 = np.array([1.015, 0.720, 0.0])
    c6 = np.array([-0.193, 1.430, 0.0])
    n7 = np.array([2.337, 1.132, 0.0])
    c8 = np.array([3.128, 0.047, 0.0])
    n9 = np.array([2.404, -1.069, 0.0])
    o2 = np.array([-2.323, -1.454, 0.0])
    o6 = np.array([-0.320, 2.646, 0.0])
    # Methyl carbons on N1, N3, N7
    c10 = n1 + 1.465 * _unit(np.array([-0.87, 0.49, 0.0]))
    c11 = n3 + 1.465 * _unit(np.array([0.00, -1.00, 0.0]))
    c12 = n7 + 1.460 * _unit(np.array([0.55, 0.84, 0.0]))
    # Imidazole C8-H
    h8 = c8 + 1.082 * _unit(np.array([0.99, 0.14, 0.0]))
    h10 = _place_methyl(c10, _unit(c10 - n1), r_ch=1.092, ref=np.array([0.0, 0.0, 1.0]), phase_deg=30.0)
    h11 = _place_methyl(c11, _unit(c11 - n3), r_ch=1.092, ref=np.array([0.0, 0.0, 1.0]), phase_deg=30.0)
    h12 = _place_methyl(c12, _unit(c12 - n7), r_ch=1.092, ref=np.array([0.0, 0.0, 1.0]), phase_deg=30.0)
    syms = (
        "N", "C", "N", "C", "C", "C", "N", "C", "N", "O", "O",
        "C", "C", "C", "H",
        "H", "H", "H", "H", "H", "H", "H", "H", "H",
    )
    coords_list = [n1, c2, n3, c4, c5, c6, n7, c8, n9, o2, o6, c10, c11, c12, h8]
    pos = tuple(tuple(float(v) for v in p) for p in coords_list) + tuple(h10 + h11 + h12)
    return MoleculeSpec(
        name="caffeine",
        formula="C8H10N4O2",
        symbols=syms,
        positions=pos,
        charge=0,
        spin=0,
        category="closed",
        description="Caffeine (24 atoms) — LoupDFT medium-size organic NMR benchmark",
        solute_indices=tuple(range(len(syms))),
        mol_ids=tuple([0] * len(syms)),
        probe_atoms=(1, 5, 7, 9, 10, 0, 2, 6, 8),
        reference_solvent="cdcl3",
    )


def _build_ala4() -> MoleculeSpec:
    """Tetra-alanine (43 atoms, matching LoupDFT tools/mgpu_data/ala4.xyz)."""
    rows = [
        ("C", -6.201637, -0.772433, -0.373347),
        ("C", -4.973971, -1.563397, -0.804230),
        ("C", -3.902807, -0.622216, -1.391403),
        ("O", -3.686071, -0.546752, -2.598047),
        ("N", -3.235439, 0.147297, -0.456825),
        ("C", -2.003444, 0.832822, -0.831885),
        ("C", -1.843709, 2.114951, -0.027075),
        ("C", -0.831047, -0.126260, -0.536445),
        ("O", -0.945109, -1.086293, 0.226940),
        ("N", 0.353546, 0.202884, -1.162201),
        ("C", 1.601123, -0.433824, -0.755470),
        ("C", 2.545159, -0.560866, -1.943135),
        ("C", 2.246827, 0.439319, 0.340054),
        ("O", 1.949534, 1.622940, 0.499737),
        ("N", 3.212243, -0.200108, 1.091074),
        ("C", 4.072197, 0.565525, 1.993898),
        ("C", 4.548402, -0.310734, 3.141904),
        ("C", 5.273251, 1.078538, 1.200076),
        ("O", 5.678169, 0.635132, 0.134704),
        ("O", 5.920130, 2.090822, 1.811213),
        ("N", -4.436619, -2.330728, 0.337490),
        ("H", -6.991071, -1.439169, -0.010000),
        ("H", -5.967650, -0.057070, 0.423327),
        ("H", -6.604915, -0.199788, -1.215836),
        ("H", -5.249798, -2.276499, -1.589025),
        ("H", -3.227206, -0.242635, 0.477054),
        ("H", -2.013975, 1.060630, -1.903384),
        ("H", -1.779495, 1.904405, 1.046684),
        ("H", -0.934447, 2.653616, -0.312670),
        ("H", -2.698157, 2.781574, -0.185357),
        ("H", 0.444022, 1.160215, -1.484310),
        ("H", 1.391442, -1.424865, -0.337866),
        ("H", 3.478336, -1.057712, -1.658655),
        ("H", 2.081321, -1.141891, -2.747361),
        ("H", 2.805569, 0.423004, -2.350067),
        ("H", 3.615242, -1.042850, 0.697934),
        ("H", 3.512238, 1.427099, 2.373653),
        ("H", 3.698380, -0.707512, 3.707112),
        ("H", 5.183881, 0.254948, 3.831381),
        ("H", 5.132961, -1.162978, 2.776667),
        ("H", 6.644314, 2.326204, 1.193670),
        ("H", -3.494711, -2.659169, 0.111866),
        ("H", -4.367011, -1.756177, 1.172188),
    ]
    syms = tuple(r[0] for r in rows)
    pos = tuple((r[1], r[2], r[3]) for r in rows)
    return MoleculeSpec(
        name="ala4",
        formula="C12H22N4O5",
        symbols=syms,
        positions=pos,
        charge=0,
        spin=0,
        category="closed",
        description="Tetra-alanine (43 atoms, matching tools/mgpu_data/ala4.xyz) — biomolecular NMR scale test",
        solute_indices=tuple(range(len(syms))),
        mol_ids=tuple([0] * len(syms)),
        probe_atoms=(2, 7, 12, 17, 4, 9, 14),
        reference_solvent="water",
    )


def _build_phenoxyl() -> MoleculeSpec:
    """Phenoxyl radical C6H5O* (C2v planar, spin=1, S=1/2) — conjugated organic radical pNMR test."""
    # Quinoid-like C2v geometry (O on +y, C1-O = 1.255 A)
    c1 = np.array([0.000, 0.895, 0.0])
    o1 = np.array([0.000, 2.150, 0.0])
    c2 = np.array([1.255, 0.165, 0.0])
    c6 = np.array([-1.255, 0.165, 0.0])
    c3 = np.array([1.225, -1.215, 0.0])
    c5 = np.array([-1.225, -1.215, 0.0])
    c4 = np.array([0.000, -1.915, 0.0])
    h2 = c2 + 1.085 * _unit(np.array([0.89, 0.45, 0.0]))
    h6 = c6 + 1.085 * _unit(np.array([-0.89, 0.45, 0.0]))
    h3 = c3 + 1.085 * _unit(np.array([0.87, -0.49, 0.0]))
    h5 = c5 + 1.085 * _unit(np.array([-0.87, -0.49, 0.0]))
    h4 = c4 + np.array([0.0, -1.085, 0.0])
    syms = ("O", "C", "C", "C", "C", "C", "C", "H", "H", "H", "H", "H")
    pos = tuple(tuple(float(v) for v in p) for p in (o1, c1, c2, c3, c4, c5, c6, h2, h3, h4, h5, h6))
    return MoleculeSpec(
        name="phenoxyl_radical",
        formula="C6H5O*",
        symbols=syms,
        positions=pos,
        charge=0,
        spin=1,
        category="open",
        description="Phenoxyl radical (S=1/2, doublet) — delocalized pi-spin density 1H/13C/17O pNMR benchmark",
        solute_indices=tuple(range(len(syms))),
        mol_ids=tuple([0] * len(syms)),
        probe_atoms=(0, 1, 2, 3, 4, 7, 8, 9),
        reference_solvent="water",
    )


def _build_tempo() -> MoleculeSpec:
    """TEMPO radical C9H18NO* (29 atoms, S=1/2, chair piperidine) — classic organic pNMR benchmark.

    Constructed with Cs chair geometry (r_NO = 1.280 A, r_NC = 1.490 A, r_CC = 1.530 A,
    r_CH = 1.095 A) and staggered equatorial/axial methyls on C2/C6 with zero steric clashes.
    """
    # Chair ring with mirror plane y=0: N1(0,0,z) - C2(+y) - C3(+y) - C4(0,0,z) - C5(-y) - C6(-y)
    n1 = np.array([1.280, 0.000, 0.180])
    o1 = np.array([2.555, 0.000, 0.290])  # r(N-O) = 1.280 A, ~5 deg out-of-plane
    c2 = np.array([0.560, 1.300, 0.020])   # r(N1-C2) = 1.495 A
    c6 = np.array([0.560, -1.300, 0.020])
    c3 = np.array([-0.890, 1.240, 0.510])  # r(C2-C3) = 1.532 A
    c5 = np.array([-0.890, -1.240, 0.510])
    c4 = np.array([-1.630, 0.000, -0.010])  # r(C3-C4) = 1.535 A

    def _tetra_substituents(center: np.ndarray, nbr1: np.ndarray, nbr2: np.ndarray,
                            r_a: float, r_b: float) -> Tuple[np.ndarray, np.ndarray]:
        """Place two tetrahedral substituents on sp3 ``center`` bonded to ``nbr1`` and ``nbr2``."""
        u1 = _unit(nbr1 - center)
        u2 = _unit(nbr2 - center)
        bis = _unit(-(u1 + u2))
        perp = _unit(np.cross(u1, u2))
        # Ensure consistent z-orientation: perp points roughly +z (axial-like)
        if perp[2] < 0.0:
            perp = -perp
        half_ang = math.radians(54.7356)
        p_a = center + r_a * (math.cos(half_ang) * bis + math.sin(half_ang) * perp)
        p_b = center + r_b * (math.cos(half_ang) * bis - math.sin(half_ang) * perp)
        return p_a, p_b

    # C2 and C6 methyls: equatorial & axial (tilt axial slightly outward to relieve 1,3-syn clash)
    c2_ax_raw, c2_eq = _tetra_substituents(c2, n1, c3, 1.535, 1.535)
    # Slight outward splay (8 deg) on the two axial methyls, matching crystal structure of TEMPO
    c2_ax = c2 + 1.535 * _unit((c2_ax_raw - c2) + np.array([0.08, 0.14, 0.0]))
    c6_ax_raw, c6_eq = _tetra_substituents(c6, n1, c5, 1.535, 1.535)
    c6_ax = c6 + 1.535 * _unit((c6_ax_raw - c6) + np.array([0.08, -0.14, 0.0]))

    # CH2 hydrogens on C3, C4, C5
    h3a, h3b = _tetra_substituents(c3, c2, c4, 1.095, 1.095)
    h4a, h4b = _tetra_substituents(c4, c3, c5, 1.095, 1.095)
    h5a, h5b = _tetra_substituents(c5, c6, c4, 1.095, 1.095)

    # Staggered methyl hydrogens
    hm_c2_eq = _place_methyl(c2_eq, _unit(c2_eq - c2), r_ch=1.093, ref=n1 - c2, phase_deg=60.0)
    hm_c2_ax = _place_methyl(c2_ax, _unit(c2_ax - c2), r_ch=1.093, ref=n1 - c2, phase_deg=60.0)
    hm_c6_eq = _place_methyl(c6_eq, _unit(c6_eq - c6), r_ch=1.093, ref=n1 - c6, phase_deg=60.0)
    hm_c6_ax = _place_methyl(c6_ax, _unit(c6_ax - c6), r_ch=1.093, ref=n1 - c6, phase_deg=60.0)

    syms: List[str] = [
        "N", "O",
        "C", "C", "C", "C", "C",  # ring C2..C6
        "C", "C", "C", "C",       # 4 methyl carbons
        "H", "H", "H", "H", "H", "H",  # ring CH2 hydrogens
    ] + ["H"] * 12
    heavy_and_ring_h = [n1, o1, c2, c3, c4, c5, c6, c2_eq, c2_ax, c6_eq, c6_ax, h3a, h3b, h4a, h4b, h5a, h5b]
    pos = tuple(tuple(float(v) for v in p) for p in heavy_and_ring_h) + tuple(
        hm_c2_eq + hm_c2_ax + hm_c6_eq + hm_c6_ax
    )
    return MoleculeSpec(
        name="tempo_radical",
        formula="C9H18NO*",
        symbols=tuple(syms),
        positions=pos,
        charge=0,
        spin=1,
        category="open",
        description="TEMPO nitroxide radical (29 atoms, S=1/2) — classic paramagnetic 14N/13C/1H pNMR benchmark",
        solute_indices=tuple(range(len(syms))),
        mol_ids=tuple([0] * len(syms)),
        probe_atoms=(0, 1, 2, 3, 4, 7, 8),
        reference_solvent="water",
    )


def _assemble_cluster(name: str, solute: MoleculeSpec,
                      waters: Sequence[Tuple[List[str], List[Tuple[float, float, float]]]],
                      description: str) -> MoleculeSpec:
    syms = list(solute.symbols)
    pos = list(solute.positions)
    mol_ids = [0] * solute.natm
    for w_idx, (wsym, wpos) in enumerate(waters, start=1):
        syms.extend(wsym)
        pos.extend(wpos)
        mol_ids.extend([w_idx] * len(wsym))
    cat = "open_cluster" if solute.is_open_shell else "cluster"
    return MoleculeSpec(
        name=name,
        formula=f"{solute.formula}({len(waters)}H2O)",
        symbols=tuple(syms),
        positions=tuple(pos),
        charge=solute.charge,
        spin=solute.spin,
        category=cat,
        description=description,
        solute_indices=tuple(range(solute.natm)),
        mol_ids=tuple(mol_ids),
        probe_atoms=solute.probe_atoms,
        reference_solvent="water",
    )


def _build_clusters(solutes: Dict[str, MoleculeSpec]) -> Dict[str, MoleculeSpec]:
    """Build clash-free microsolvated cluster benchmarks for Full-QM vs Level 0/1/2/3A/3B ablations."""
    clusters: Dict[str, MoleculeSpec] = {}

    # 1. Acetone + 4 H2O: 2 waters H-bonded to carbonyl O lone pairs + 2 second-shell bridging waters
    ace = solutes["acetone"]
    o_ace = np.asarray(ace.positions[1])
    w1 = _place_water_hbond(o_ace, np.array([0.78, 0.62, 0.15]), r_hb=1.88, free_h_ref=np.array([0.0, 0.0, 1.0]))
    w2 = _place_water_hbond(o_ace, np.array([-0.78, 0.62, -0.15]), r_hb=1.88, free_h_ref=np.array([0.0, 0.0, -1.0]))
    # 2 secondary waters H-bonded to w1 and w2 oxygens
    w3 = _place_water_hbond(np.asarray(w1[1][0]), np.array([0.45, 0.85, -0.25]), r_hb=1.92,
                            free_h_ref=np.array([0.0, 0.0, -1.0]))
    w4 = _place_water_hbond(np.asarray(w2[1][0]), np.array([-0.45, 0.85, 0.25]), r_hb=1.92,
                            free_h_ref=np.array([0.0, 0.0, 1.0]))
    clusters["acetone_4h2o"] = _assemble_cluster(
        "acetone_4h2o", ace, [w1, w2, w3, w4],
        "Acetone + 4 H2O microsolvated cluster (2 carbonyl H-bonds + 2 2nd-shell waters)",
    )

    # 2. Glycine zwitterion + 6 H2O: 3 waters around -COO-, 3 waters accepting from -NH3+
    gly = solutes["glycine_zwitterion"]
    o1_gly = np.asarray(gly.positions[3])
    o2_gly = np.asarray(gly.positions[4])
    nh1 = np.asarray(gly.positions[7])
    nh2 = np.asarray(gly.positions[8])
    nh3 = np.asarray(gly.positions[9])
    n_gly = np.asarray(gly.positions[2])
    gw1 = _place_water_hbond(o1_gly, np.array([0.85, 0.42, -0.32]), r_hb=1.82, free_h_ref=np.array([0.0, 0.0, -1.0]))
    gw2 = _place_water_hbond(o2_gly, np.array([0.80, -0.55, 0.24]), r_hb=1.82, free_h_ref=np.array([0.0, 0.0, 1.0]))
    gw3 = _place_water_hbond(o2_gly, np.array([-0.25, -0.92, -0.30]), r_hb=1.88, free_h_ref=np.array([0.0, 0.0, -1.0]))
    gw4 = _place_water_acceptor(nh1, _unit(nh1 - n_gly + np.array([-0.15, 0.60, 0.50])), r_hb=1.85,
                                plane_ref=np.array([1.0, 0.0, 0.0]))
    gw5 = _place_water_acceptor(nh2, _unit(nh2 - n_gly), r_hb=1.85, plane_ref=np.array([0.0, 1.0, 0.0]))
    gw6 = _place_water_acceptor(nh3, _unit(nh3 - n_gly), r_hb=1.85, plane_ref=np.array([0.0, 1.0, 0.0]))
    clusters["glycine_6h2o"] = _assemble_cluster(
        "glycine_6h2o", gly, [gw1, gw2, gw3, gw4, gw5, gw6],
        "Glycine zwitterion + 6 H2O (3 carboxylate donors + 3 ammonium acceptors)",
    )

    # 3. Pyridine + 3 H2O: 1 direct N...H-O H-bond + 2 flanking waters H-bonded to w1
    pyr = solutes["pyridine"]
    n_pyr = np.asarray(pyr.positions[0])
    pw1 = _place_water_hbond(n_pyr, np.array([0.0, 1.0, 0.0]), r_hb=1.90, free_h_ref=np.array([0.0, 0.0, 1.0]))
    pw2 = _place_water_hbond(np.asarray(pw1[1][0]), np.array([0.82, 0.48, -0.32]), r_hb=1.90,
                             free_h_ref=np.array([0.0, 0.0, -1.0]))
    pw3 = _place_water_hbond(np.asarray(pw1[1][0]), np.array([-0.82, 0.48, -0.32]), r_hb=1.90,
                             free_h_ref=np.array([0.0, 0.0, -1.0]))
    clusters["pyridine_3h2o"] = _assemble_cluster(
        "pyridine_3h2o", pyr, [pw1, pw2, pw3],
        "Pyridine + 3 H2O (direct N...H-O H-bond + 2 secondary waters) — 15N shift ablation",
    )

    # 4. Acetate + 2 H2O: 2 strong anionic O-...H-O H-bonds
    ac = solutes["acetate"]
    o1_ac = np.asarray(ac.positions[2])
    o2_ac = np.asarray(ac.positions[3])
    aw1 = _place_water_hbond(o1_ac, np.array([0.65, 0.72, 0.24]), r_hb=1.80, free_h_ref=np.array([0.0, 0.0, 1.0]))
    aw2 = _place_water_hbond(o2_ac, np.array([0.65, -0.72, -0.24]), r_hb=1.80, free_h_ref=np.array([0.0, 0.0, -1.0]))
    clusters["acetate_2h2o"] = _assemble_cluster(
        "acetate_2h2o", ac, [aw1, aw2],
        "Acetate anion + 2 H2O (strong anionic H-bonds) — spill-out & 13C/17O ablation",
    )

    # 5. TEMPO + 3 H2O: 2 waters H-bonded to nitroxide O* lone pairs + 1 outer bridging water
    tmp = solutes["tempo_radical"]
    o_tmp = np.asarray(tmp.positions[1])
    tw1 = _place_water_hbond(o_tmp, np.array([0.75, 0.62, 0.22]), r_hb=1.88, free_h_ref=np.array([0.0, 0.0, 1.0]))
    tw2 = _place_water_hbond(o_tmp, np.array([0.75, -0.62, -0.22]), r_hb=1.88, free_h_ref=np.array([0.0, 0.0, -1.0]))
    tw3 = _place_water_hbond(np.asarray(tw1[1][0]), np.array([0.85, 0.25, -0.45]), r_hb=1.92,
                             free_h_ref=np.array([0.0, 1.0, 0.0]))
    clusters["tempo_3h2o"] = _assemble_cluster(
        "tempo_3h2o", tmp, [tw1, tw2, tw3],
        "TEMPO radical + 3 H2O (nitroxide H-bond microsolvation) — open-shell solvated pNMR ablation",
    )

    return clusters


def _build_catalog() -> Dict[str, MoleculeSpec]:
    """Assemble the complete catalog of closed-shell, open-shell, and cluster benchmarks."""
    base: Dict[str, MoleculeSpec] = {
        # --- Closed-shell solutes ---
        "water": MoleculeSpec(
            name="water",
            formula="H2O",
            symbols=("O", "H", "H"),
            positions=((0.0, 0.0, 0.1173), (0.0, 0.7572, -0.4692), (0.0, -0.7572, -0.4692)),
            charge=0,
            spin=0,
            category="closed",
            description="Water molecule (C2v equilibrium) — fast sanity & parity test",
            solute_indices=(0, 1, 2),
            mol_ids=(0, 0, 0),
            probe_atoms=(0, 1),
            reference_solvent="water",
        ),
        "tms": _build_tms(),
        "alanine": MoleculeSpec(
            name="alanine",
            formula="C3H7NO2",
            symbols=("C", "C", "C", "O", "O", "N", "H", "H", "H", "H", "H", "H", "H"),
            positions=(
                (-0.485093, 1.337707, -0.054333),
                (-0.323783, -0.164348, -0.247555),
                (1.103151, -0.648963, 0.043992),
                (1.413214, -1.730970, 0.523187),
                (2.065777, 0.199070, -0.368989),
                (-1.279420, -0.857531, 0.639899),
                (-1.521019, 1.650750, -0.225901),
                (-0.197044, 1.644569, 0.957712),
                (0.144527, 1.893533, -0.757632),
                (-0.545342, -0.435035, -1.286063),
                (2.896626, -0.262236, -0.128486),
                (-2.219944, -0.771892, 0.260003),
                (-1.051651, -1.854654, 0.644166),
            ),
            charge=0,
            spin=0,
            category="closed",
            description="L-Alanine neutral (13 atoms, matching LoupDFT tests) — core closed-shell NMR benchmark",
            solute_indices=tuple(range(13)),
            mol_ids=tuple([0] * 13),
            probe_atoms=(0, 1, 2, 3, 4, 5),
            reference_solvent="water",
        ),
        "caffeine": _build_caffeine(),
        "acetate": _build_acetate(),
        "glycine_zwitterion": _build_glycine_zwitterion(),
        "acetone": _build_acetone(),
        "pyridine": _build_pyridine(),
        "benzene": _build_benzene(),
        "ala4": _build_ala4(),
        # --- Open-shell radicals & triplets ---
        "oh_radical": MoleculeSpec(
            name="oh_radical",
            formula="OH*",
            symbols=("O", "H"),
            positions=((0.0, 0.0, 0.0), (0.0, 0.0, 0.970)),
            charge=0,
            spin=1,
            category="open",
            description="Hydroxyl radical (S=1/2, doublet) — minimal open-shell UKS GIAO & hyperfine test",
            solute_indices=(0, 1),
            mol_ids=(0, 0),
            probe_atoms=(0, 1),
            reference_solvent="water",
        ),
        "no2_radical": MoleculeSpec(
            name="no2_radical",
            formula="NO2*",
            symbols=("N", "O", "O"),
            positions=(
                (0.0, 0.0, 0.320),
                (0.0, 1.1021, -0.1463),
                (0.0, -1.1021, -0.1463),
            ),
            charge=0,
            spin=1,
            category="open",
            description="Nitrogen dioxide radical (S=1/2, r_NO=1.197 A, 134.1 deg) — classic 14N/17O hyperfine benchmark",
            solute_indices=(0, 1, 2),
            mol_ids=(0, 0, 0),
            probe_atoms=(0, 1),
            reference_solvent="water",
        ),
        "ch3_radical": MoleculeSpec(
            name="ch3_radical",
            formula="CH3*",
            symbols=("C", "H", "H", "H"),
            positions=(
                (0.0, 0.0, 0.0),
                (1.079, 0.0, 0.0),
                (-0.5395, 0.93444, 0.0),
                (-0.5395, -0.93444, 0.0),
            ),
            charge=0,
            spin=1,
            category="open",
            description="Methyl radical (D3h planar, S=1/2) — spin-polarization 1H/13C Fermi-contact test",
            solute_indices=(0, 1, 2, 3),
            mol_ids=(0, 0, 0, 0),
            probe_atoms=(0, 1),
            reference_solvent="cdcl3",
        ),
        "o2_triplet": MoleculeSpec(
            name="o2_triplet",
            formula="O2",
            symbols=("O", "O"),
            positions=((0.0, 0.0, -0.604), (0.0, 0.0, 0.604)),
            charge=0,
            spin=2,
            category="open",
            description="Dioxygen ground state (3Sigma_g-, S=1 triplet, r_OO=1.208 A) — S=1 UKS & pNMR test",
            solute_indices=(0, 1),
            mol_ids=(0, 0),
            probe_atoms=(0,),
            reference_solvent="water",
        ),
        "phenoxyl_radical": _build_phenoxyl(),
        "tempo_radical": _build_tempo(),
    }
    base.update(_build_clusters(base))
    return base


MOLECULES: Dict[str, MoleculeSpec] = _build_catalog()


def get_molecule(name: str) -> MoleculeSpec:
    """Look up a benchmark molecule or microsolvated cluster by name."""
    key = name.strip().lower()
    if key not in MOLECULES:
        raise KeyError(f"Unknown molecule {name!r}; available: {sorted(MOLECULES)}")
    return MOLECULES[key]


def list_molecules(category: Optional[str] = None) -> List[str]:
    """Return sorted molecule names, optionally filtered by category."""
    if category is None:
        return sorted(MOLECULES.keys())
    return sorted(k for k, v in MOLECULES.items() if v.category == category)


def build_solvated_water_box(solute: MoleculeSpec, box_length_ang: float = 20.0,
                             min_dist_ang: float = 2.6, seed: int = 42):
    """Build a simple periodic cubic water box around ``solute`` for Mode A/B demos and benchmarks.

    Places rigid H2O molecules on a jittered cubic lattice at ~0.997 g/cm^3 excluding
    any water within ``min_dist_ang`` of any solute atom. Returns ``(atoms, mol_ids, qm_mol_ids)``.
    """
    from ase import Atoms

    rng = np.random.default_rng(seed)
    L = float(box_length_ang)
    # Center solute at box center
    sol_pos = solute.coords_ang().copy()
    sol_pos -= sol_pos.mean(axis=0, keepdims=True)
    sol_pos += 0.5 * L

    syms: List[str] = list(solute.symbols)
    pos: List[np.ndarray] = [p for p in sol_pos]
    mol_ids: List[int] = [0] * solute.natm

    # Water molecular volume ~29.9 A^3 -> lattice spacing ~3.10 A
    n_side = max(3, int(round(L / 3.12)))
    spacing = L / n_side
    r_oh = 0.958
    half_ang = math.radians(52.25)
    h1_loc = np.array([0.0, r_oh * math.sin(half_ang), r_oh * math.cos(half_ang)])
    h2_loc = np.array([0.0, -r_oh * math.sin(half_ang), r_oh * math.cos(half_ang)])

    mid = 1
    for ix in range(n_side):
        for iy in range(n_side):
            for iz in range(n_side):
                o_pos = (np.array([ix + 0.5, iy + 0.5, iz + 0.5]) * spacing
                         + rng.uniform(-0.22, 0.22, size=3)) % L
                # Check minimum-image distance to solute atoms
                diff = sol_pos - o_pos[None, :]
                diff -= L * np.round(diff / L)
                if np.min(np.linalg.norm(diff, axis=1)) < min_dist_ang:
                    continue
                # Random 3D rotation via QR of Gaussian matrix
                q, r = np.linalg.qr(rng.standard_normal((3, 3)))
                q *= np.sign(np.diag(r))
                if np.linalg.det(q) < 0:
                    q[:, 0] *= -1.0
                h1 = o_pos + q @ h1_loc
                h2 = o_pos + q @ h2_loc
                # Check H distances to solute
                ok = True
                for hp in (h1, h2):
                    dh = sol_pos - hp[None, :]
                    dh -= L * np.round(dh / L)
                    if np.min(np.linalg.norm(dh, axis=1)) < (min_dist_ang - 0.5):
                        ok = False
                        break
                if not ok:
                    continue
                syms.extend(["O", "H", "H"])
                pos.extend([o_pos, h1, h2])
                mol_ids.extend([mid, mid, mid])
                mid += 1

    atoms = Atoms(symbols=syms, positions=np.asarray(pos, dtype=np.float64),
                  cell=np.eye(3) * L, pbc=True)
    atoms.arrays["mol_id"] = np.asarray(mol_ids, dtype=np.int32)
    atoms.info["solute_name"] = solute.name
    atoms.info["charge"] = solute.charge
    atoms.info["spin"] = solute.spin
    return atoms, np.asarray(mol_ids, dtype=np.int32), (0,)


def validate_catalog() -> Dict[str, Dict[str, float]]:
    """Sanity-check all catalog geometries for electron count parity and absence of steric clashes."""
    Z_MAP = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "Si": 14, "P": 15, "S": 16, "Cl": 17}
    summary: Dict[str, Dict[str, float]] = {}
    for name, spec in MOLECULES.items():
        pos = spec.coords_ang()
        n = spec.natm
        assert pos.shape == (n, 3), f"{name}: bad shape {pos.shape}"
        assert np.all(np.isfinite(pos)), f"{name}: non-finite coords"
        nelec = sum(Z_MAP[s] for s in spec.symbols) - spec.charge
        assert (nelec - spec.spin) % 2 == 0 and nelec >= spec.spin, (
            f"{name}: incompatible nelec={nelec} and spin={spec.spin}"
        )
        dmat = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
        np.fill_diagonal(dmat, np.inf)
        dmin = float(dmat.min())
        assert dmin >= 0.90, f"{name}: severe clash dmin={dmin:.3f} A"
        summary[name] = {"natm": float(n), "nelec": float(nelec), "dmin_ang": dmin}
    return summary
