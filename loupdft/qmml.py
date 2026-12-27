"""Cross-engine QM/MACE solvation, embedding, snapshot NMR, and coupled QM/ML-MD orchestrator.

MIT-licensed pure-Python module bridging LoupDFT (molecular GTO SCF, analytical nuclear gradients,
closed-shell/open-shell GIAO NMR, and paramagnetic hyperfine/pNMR) with LoupMD (zero-fine-tuning
MACE foundation models, including MACE-POLAR-1-M/-L external-field polarizable embedding).

License boundary: ``loupmd`` is imported strictly lazily inside runtime methods and NEVER linked
against ``libloupdft.so``, keeping LoupDFT pure MIT.

Primary references:
  - Kabsch, Acta Crystallogr. A 32, 922 (1976); A 34, 827 (1978) (optimal superposition).
  - Live & Chan, Anal. Chem. 42, 791 (1970) (bulk magnetic susceptibility correction).
  - Batatia et al., arXiv:2602.19411 (2026) (MACE-POLAR-1 Gaussian multipole external-field coupling).
  - Olsen, Aidas & Kongsted, J. Chem. Theory Comput. 6, 3721 (2010) (Polarizable Embedding).
  - Laio, VandeVondele & Rothlisberger, J. Chem. Phys. 116, 6941 (2002) (Gaussian-smeared QM/MM).
  - Leimkuhler & Matthews, Appl. Math. Res. Express 2013, 34 (2013) (BAOAB Langevin integrator).
  - Flaig, Beer & Ochsenfeld, J. Chem. Theory Comput. 8, 2260 (2012) (semi-explicit NMR shells).
  - Dracinsky & Bour, J. Chem. Theory Comput. 6, 288 (2010) (MD snapshot NMR convergence).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field, replace
from functools import lru_cache
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union
import warnings

import numpy as np

# =============================================================================
# Physical Constants & Explicit Unit Conversions (CODATA 2018)
# =============================================================================

BOHR_TO_ANG: float = 0.529177210903
ANG_TO_BOHR: float = 1.0 / BOHR_TO_ANG
HA_TO_EV: float = 27.211386245988
EV_TO_HA: float = 1.0 / HA_TO_EV
HA_BOHR_TO_EV_ANG: float = HA_TO_EV / BOHR_TO_ANG
EV_ANG_TO_HA_BOHR: float = BOHR_TO_ANG / HA_TO_EV
KB_EV_K: float = 8.617333262145e-5
# Internal MD time unit for (amu, Angstrom, eV): 1 unit = sqrt(amu * A^2 / eV) = 10.18050571 fs
_AMU_KG: float = 1.66053906660e-27
_E_CHARGE_C: float = 1.602176634e-19
_ANG_M: float = 1.0e-10
ASE_TIME_TO_FS: float = math.sqrt(_AMU_KG * (_ANG_M ** 2) / _E_CHARGE_C) * 1.0e15
FS_TO_ASE_TIME: float = 1.0 / ASE_TIME_TO_FS

# MACE-POLAR-1 native Gaussian density and probe widths (Batatia et al. 2026)
POLAR_SIGMA_D_ANG: float = 1.5
POLAR_SIGMA_F_ANG: Tuple[float, float] = (1.5, 3.0)
POLAR_SIGMA_D_BOHR: float = POLAR_SIGMA_D_ANG / BOHR_TO_ANG
POLAR_SIGMA_F_BOHR: Tuple[float, float] = (
    POLAR_SIGMA_F_ANG[0] / BOHR_TO_ANG,
    POLAR_SIGMA_F_ANG[1] / BOHR_TO_ANG,
)

# Standard atomic masses (amu) for standalone fallback when ASE is not invoked
_ATOMIC_MASSES: Dict[str, float] = {
    "H": 1.00794, "D": 2.01410, "He": 4.00260, "Li": 6.941, "Be": 9.01218,
    "B": 10.811, "C": 12.0107, "N": 14.0067, "O": 15.9994, "F": 18.9984,
    "Ne": 20.1797, "Na": 22.9898, "Mg": 24.3050, "Al": 26.9815, "Si": 28.0855,
    "P": 30.9738, "S": 32.065, "Cl": 35.453, "Ar": 39.948, "K": 39.0983,
    "Ca": 40.078, "Br": 79.904, "I": 126.9045,
}

# Universal UFF-style LJ 12-6 parameters (sigma [A], epsilon [eV]) for non-electrostatic Q-E coupling
# Rappe et al., J. Am. Chem. Soc. 114, 10024 (1992) (x_i = 2^(1/6) * sigma_i, D_i in kcal/mol -> eV)
_KCAL_TO_EV: float = 0.0433641153087705
_UFF_LJ: Dict[str, Tuple[float, float]] = {
    "H": (2.5711, 0.044 * _KCAL_TO_EV),
    "C": (3.4309, 0.105 * _KCAL_TO_EV),
    "N": (3.2607, 0.069 * _KCAL_TO_EV),
    "O": (3.1181, 0.060 * _KCAL_TO_EV),
    "F": (2.9970, 0.050 * _KCAL_TO_EV),
    "Si": (3.8264, 0.402 * _KCAL_TO_EV),
    "P": (3.6946, 0.305 * _KCAL_TO_EV),
    "S": (3.5948, 0.274 * _KCAL_TO_EV),
    "Cl": (3.5164, 0.227 * _KCAL_TO_EV),
    "Br": (3.7322, 0.251 * _KCAL_TO_EV),
    "I": (4.0090, 0.339 * _KCAL_TO_EV),
}

# Classical fallback solvent charges & isotropic polarizabilities (Bohr^3)
_DEFAULT_WATER_CHARGES: Dict[str, float] = {"O": -0.834, "H": 0.417}
_DEFAULT_ISOTROPIC_ALPHA_BOHR3: Dict[str, float] = {
    "H": 2.7927, "C": 8.780, "N": 7.430, "O": 5.7494,
    "F": 3.760, "Si": 24.0, "P": 18.0, "S": 19.60, "Cl": 14.70,
}


def split_cloud_sigma_bohr(element: str) -> float:
    """Electron-cloud Gaussian width (Bohr), as in solvation.nucleus_cloud_params."""
    from .solvation import nc_cloud_sigma_bohr
    return nc_cloud_sigma_bohr(element)


def _split_params(species: Sequence[str], sigma_override_ang: Optional[Dict[str, float]] = None):
    """(z_val (N,), cloud_sigma (N,) Bohr) per atom; sigma_override_ang: {element: sigma (A)}."""
    from .solvation import NC_ZVAL, _cloud_widths
    missing = sorted(set(species) - NC_ZVAL.keys())
    if missing:
        raise ValueError(f"charge_split has no valence data for {missing}")
    return _cloud_widths(species, sigma_ang=sigma_override_ang)


def _pauli_wall_arrays(species: Sequence[str], wall_map: Optional[Dict[str, Any]]):
    """Per-site (amplitudes Ha, exponents Bohr^-2) from {element: (A, beta)}; elements not in the map get none."""
    if not wall_map:
        return None
    amps = np.array([float(wall_map[e][0]) if e in wall_map else 0.0 for e in species], dtype=np.float64)
    betas = np.array([float(wall_map[e][1]) if e in wall_map else 1.0 for e in species], dtype=np.float64)
    if not np.any(amps > 0.0):
        return None
    return {"amplitudes": amps, "exponents": betas}


# =============================================================================
# Geometry, PBC Whole-Molecule Carving, and Kabsch Alignment Utilities
# =============================================================================

@dataclass
class CarvedDroplet:
    """Result of unwrapping a solute and carving a whole-molecule solvent droplet."""

    qm_indices: np.ndarray          # indices into input frame (solute first, then 1st-shell QM)
    solute_indices: np.ndarray      # indices into input frame belonging to qm_mol_ids
    emb_indices: np.ndarray         # explicit embedding shell E indices (whole molecules)
    outer_indices: np.ndarray       # atoms beyond r_drop (represented by outer continuum)
    qm_positions: np.ndarray        # (N_Q, 3) Angstrom, solute COM centered at origin
    qm_species: List[str]
    qm_mol_ids: np.ndarray          # (N_Q,) molecule IDs
    emb_positions: np.ndarray       # (N_E, 3) Angstrom, whole-molecule MIC around origin
    emb_species: List[str]
    emb_mol_ids: np.ndarray         # (N_E,) molecule IDs
    solute_com_orig: np.ndarray     # (3,) Angstrom, unwrapped solute COM in original frame
    needs_outer_continuum: bool     # True if outer molecules were truncated or cell was periodic
    n_qm_solvent_mols: int = 0
    n_emb_mols: int = 0
    n_outer_mols: int = 0
    cell: Optional[np.ndarray] = None   # (3, 3) Angstrom, periodic input only


def _mic_vectors(vecs: np.ndarray, cell: np.ndarray, inv_cell: np.ndarray) -> np.ndarray:
    """Apply general triclinic minimum-image convention to displacement vectors ``vecs`` (..., 3)."""
    frac = vecs @ inv_cell
    frac -= np.round(frac)
    return frac @ cell


def _unwrap_molecule(pos: np.ndarray, cell: Optional[np.ndarray],
                     inv_cell: Optional[np.ndarray]) -> np.ndarray:
    """Unwrap a single molecule's coordinates so no internal bond spans a periodic boundary.

    Uses a Prim-style greedy spanning tree anchored at atom 0 (shortest MIC edge next), which
    handles arbitrary atom orderings inside a molecule without splitting covalent bonds.
    """
    n = len(pos)
    if n <= 1 or cell is None or inv_cell is None:
        return pos.copy()
    unwrapped = np.empty_like(pos)
    unwrapped[0] = pos[0]
    placed = np.zeros(n, dtype=bool)
    placed[0] = True
    # Precompute pairwise MIC displacements from original positions
    for _ in range(n - 1):
        best_dist = np.inf
        best_u = -1
        best_v = -1
        best_vec = None
        placed_idx = np.flatnonzero(placed)
        rem_idx = np.flatnonzero(~placed)
        # Compute MIC vectors between all remaining atoms and placed atoms
        diffs = pos[rem_idx, None, :] - pos[None, placed_idx, :]
        mic = _mic_vectors(diffs, cell, inv_cell)
        dists = np.linalg.norm(mic, axis=2)
        flat_min = int(np.argmin(dists))
        r_i, p_i = divmod(flat_min, len(placed_idx))
        best_v = int(rem_idx[r_i])
        best_u = int(placed_idx[p_i])
        best_vec = mic[r_i, p_i]
        best_dist = float(dists[r_i, p_i])
        if not np.isfinite(best_dist):
            best_vec = pos[best_v] - pos[best_u]
        unwrapped[best_v] = unwrapped[best_u] + best_vec
        placed[best_v] = True
    return unwrapped


def _masses_for(species: Sequence[str], masses: Optional[Sequence[float]] = None) -> np.ndarray:
    if masses is not None:
        arr = np.asarray(masses, dtype=np.float64)
        if len(arr) == len(species):
            return arr
    return np.asarray([_ATOMIC_MASSES.get(s, 12.0) for s in species], dtype=np.float64)


def unwrap_and_carve_droplet(
    positions: np.ndarray,
    cell: Optional[np.ndarray],
    species: Sequence[str],
    mol_ids: Sequence[int],
    qm_mol_ids: Sequence[int],
    r_qm_shell: float = 0.0,
    r_drop: Optional[float] = 15.0,
    masses: Optional[Sequence[float]] = None,
) -> CarvedDroplet:
    """Unwrap solute, minimum-image-wrap whole solvent molecules by COM, and partition Q / E / outer.

    Parameters
    ----------
    positions : (N, 3) array_like
        Atomic coordinates in Angstrom (wrapped or unwrapped).
    cell : (3, 3) array_like or None
        Periodic lattice vectors as rows (Angstrom). ``None`` (or near-zero determinant) treats
        the frame as non-periodic.
    species : sequence of str
        Element symbols of length ``N``.
    mol_ids : sequence of int
        Whole-molecule identifier per atom (length ``N``). Atoms sharing a ``mol_id`` are ALWAYS
        kept together and wrapped rigidly as one intact neutral unit (never splitting bonds).
    qm_mol_ids : sequence of int
        Molecule IDs defining the mandatory solute core (e.g. ``(0,)``).
    r_qm_shell : float, default 0.0
        Radius (Angstrom) around any solute atom for promoting whole 1st-solvation-shell solvent
        molecules into the inner QM core ``Q``. ``0.0`` keeps only ``qm_mol_ids`` in ``Q``.
    r_drop : float or None, default 15.0
        Droplet cutoff radius (Angstrom, COM-to-solute-COM or minimum distance) for explicit
        embedding shell ``E``. Whole molecules outside ``r_drop`` are omitted and represented by
        an outer continuum (``needs_outer_continuum=True``). ``None`` includes all remaining molecules.
    masses : sequence of float, optional
        Atomic masses (amu) for COM calculation.

    Returns
    -------
    CarvedDroplet
        Unwrapped, solute-centered coordinates and index partitions for ``Q``, ``E``, and ``outer``.
    """
    pos = np.asarray(positions, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"positions must have shape (N, 3), got {pos.shape}")
    n = pos.shape[0]
    syms = [str(s) for s in species]
    mids = np.asarray(mol_ids, dtype=np.int64)
    if len(syms) != n or len(mids) != n:
        raise ValueError("positions, species, and mol_ids must have identical length")
    mass_arr = _masses_for(syms, masses)
    qm_set = {int(m) for m in qm_mol_ids}
    if not qm_set:
        raise ValueError("qm_mol_ids must contain at least one molecule ID")

    cell_arr: Optional[np.ndarray] = None
    inv_cell: Optional[np.ndarray] = None
    is_periodic = False
    if cell is not None:
        c = np.asarray(cell, dtype=np.float64)
        if c.shape == (3,):
            c = np.diag(c)
        if c.shape != (3, 3):
            raise ValueError(f"cell must have shape (3, 3) or (3,), got {c.shape}")
        if abs(float(np.linalg.det(c))) > 1e-8:
            cell_arr = c
            inv_cell = np.linalg.inv(c)
            is_periodic = True

    # Group atom indices by mol_id while preserving deterministic order
    mol_to_idx: Dict[int, np.ndarray] = {}
    unique_mids = []
    seen = set()
    for mid in mids:
        im = int(mid)
        if im not in seen:
            seen.add(im)
            unique_mids.append(im)
    for im in unique_mids:
        mol_to_idx[im] = np.flatnonzero(mids == im)

    missing = qm_set - set(mol_to_idx.keys())
    if missing:
        raise ValueError(f"qm_mol_ids {sorted(missing)} not found in mol_ids")

    # Step 1: Unwrap each molecule internally and assemble the solute core
    unwrapped_mols: Dict[int, np.ndarray] = {}
    for im, idx in mol_to_idx.items():
        unwrapped_mols[im] = _unwrap_molecule(pos[idx], cell_arr, inv_cell)

    # Anchor solute molecules relative to the first solute molecule so multi-molecule solute cores stay intact
    solute_mid_list = [im for im in unique_mids if im in qm_set]
    anchor_mid = solute_mid_list[0]
    anchor_idx = mol_to_idx[anchor_mid]
    anchor_m = mass_arr[anchor_idx]
    anchor_com = np.sum(unwrapped_mols[anchor_mid] * anchor_m[:, None], axis=0) / np.sum(anchor_m)

    for im in solute_mid_list[1:]:
        idx = mol_to_idx[im]
        m = mass_arr[idx]
        com = np.sum(unwrapped_mols[im] * m[:, None], axis=0) / np.sum(m)
        if is_periodic:
            disp = _mic_vectors(com - anchor_com, cell_arr, inv_cell)
            unwrapped_mols[im] = unwrapped_mols[im] + (anchor_com + disp - com)

    solute_indices = np.concatenate([mol_to_idx[im] for im in solute_mid_list])
    solute_pos_raw = np.vstack([unwrapped_mols[im] for im in solute_mid_list])
    solute_masses = mass_arr[solute_indices]
    solute_com = np.sum(solute_pos_raw * solute_masses[:, None], axis=0) / np.sum(solute_masses)
    solute_pos_centered = solute_pos_raw - solute_com[None, :]

    # Step 2: Wrap every non-solute molecule rigidly by its COM around solute_com and classify Q / E / outer
    qm_extra_indices: List[np.ndarray] = []
    qm_extra_pos: List[np.ndarray] = []
    emb_idx_list: List[np.ndarray] = []
    emb_pos_list: List[np.ndarray] = []
    outer_idx_list: List[np.ndarray] = []

    n_qm_solv = 0
    n_emb_mols = 0
    n_outer_mols = 0

    for im in unique_mids:
        if im in qm_set:
            continue
        idx = mol_to_idx[im]
        m_pos = unwrapped_mols[im]
        m_w = mass_arr[idx]
        m_com = np.sum(m_pos * m_w[:, None], axis=0) / np.sum(m_w)
        raw_disp = m_com - solute_com
        mic_disp = _mic_vectors(raw_disp, cell_arr, inv_cell) if is_periodic else raw_disp
        # Shift molecule rigidly so its COM sits at mic_disp relative to origin (solute COM)
        m_pos_centered = (m_pos - m_com[None, :]) + mic_disp[None, :]

        # Minimum atom-atom distance to solute for 1st-shell QM promotion
        d_min_solute = float(
            np.min(np.linalg.norm(m_pos_centered[:, None, :] - solute_pos_centered[None, :, :], axis=2))
        )
        d_com = float(np.linalg.norm(mic_disp))

        if r_qm_shell > 0.0 and d_min_solute <= r_qm_shell:
            qm_extra_indices.append(idx)
            qm_extra_pos.append(m_pos_centered)
            n_qm_solv += 1
        elif r_drop is None or min(d_com, d_min_solute) <= float(r_drop):
            emb_idx_list.append(idx)
            emb_pos_list.append(m_pos_centered)
            n_emb_mols += 1
        else:
            outer_idx_list.append(idx)
            n_outer_mols += 1

    qm_indices = np.concatenate([solute_indices] + qm_extra_indices) if qm_extra_indices else solute_indices
    qm_positions = np.vstack([solute_pos_centered] + qm_extra_pos) if qm_extra_pos else solute_pos_centered
    emb_indices = np.concatenate(emb_idx_list) if emb_idx_list else np.empty(0, dtype=np.int64)
    emb_positions = np.vstack(emb_pos_list) if emb_pos_list else np.empty((0, 3), dtype=np.float64)
    outer_indices = np.concatenate(outer_idx_list) if outer_idx_list else np.empty(0, dtype=np.int64)

    return CarvedDroplet(
        qm_indices=qm_indices,
        solute_indices=solute_indices,
        emb_indices=emb_indices,
        outer_indices=outer_indices,
        qm_positions=qm_positions,
        qm_species=[syms[i] for i in qm_indices],
        qm_mol_ids=mids[qm_indices],
        emb_positions=emb_positions,
        emb_species=[syms[i] for i in emb_indices],
        emb_mol_ids=mids[emb_indices],
        solute_com_orig=solute_com,
        needs_outer_continuum=bool(is_periodic or len(outer_indices) > 0),
        n_qm_solvent_mols=n_qm_solv,
        n_emb_mols=n_emb_mols,
        n_outer_mols=n_outer_mols,
        cell=cell_arr,
    )


@dataclass(frozen=True)
class KabschResult:
    """Optimal rigid alignment mapping ``coords`` onto ``ref_coords``."""

    rotation: np.ndarray     # (3, 3) proper orthogonal R (det R = +1): aligned = coords @ R.T + translation
    translation: np.ndarray  # (3,) translation vector in target frame
    aligned: np.ndarray      # (N, 3) aligned coordinates
    rmsd: float              # root-mean-square deviation after alignment (same units as input)


def kabsch_align(
    coords: np.ndarray,
    ref_coords: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> KabschResult:
    """Kabsch optimal proper rotation aligning ``coords`` onto ``ref_coords`` (Kabsch 1976/1978).

    Returns ``KabschResult`` with ``aligned = coords @ rotation.T + translation`` and ``det(rotation) == +1``.
    """
    p = np.asarray(coords, dtype=np.float64)
    q = np.asarray(ref_coords, dtype=np.float64)
    if p.shape != q.shape or p.ndim != 2 or p.shape[1] != 3:
        raise ValueError(f"coords {p.shape} and ref_coords {q.shape} must both have shape (N, 3)")
    n = p.shape[0]
    if n == 0:
        raise ValueError("kabsch_align requires at least one point")
    if weights is None:
        w = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if len(w) != n or np.any(w < 0) or np.sum(w) <= 0:
            raise ValueError("weights must be non-negative with positive sum and length N")
        w = w / np.sum(w)

    p_mean = np.sum(p * w[:, None], axis=0)
    q_mean = np.sum(q * w[:, None], axis=0)
    pc = p - p_mean[None, :]
    qc = q - q_mean[None, :]

    if n == 1:
        rot = np.eye(3, dtype=np.float64)
    else:
        # Covariance H = sum_i w_i pc_i^T qc_i = pc^T diag(w) qc
        cov = (pc * w[:, None]).T @ qc
        u, _, vt = np.linalg.svd(cov)
        d = 1.0 if np.linalg.det(vt.T @ u.T) >= 0.0 else -1.0
        corr = np.diag([1.0, 1.0, d])
        rot = vt.T @ corr @ u.T  # maps row-vector pc -> pc @ rot.T

    translation = q_mean - p_mean @ rot.T
    aligned = p @ rot.T + translation[None, :]
    rmsd = float(math.sqrt(max(0.0, float(np.sum(w * np.sum((aligned - q) ** 2, axis=1))))))
    return KabschResult(rotation=rot, translation=translation, aligned=aligned, rmsd=rmsd)


def rotate_shielding_tensors(sigma: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Rotate rank-2 NMR shielding tensors ``(natm, 3, 3)`` by proper orthogonal ``rotation`` (3, 3).

    If coordinates were mapped via ``r_aligned = r_orig @ R.T + t``, then shielding tensors computed
    in the aligned frame transform back into the original frame via ``R.T @ sigma_aligned @ R``,
    while mapping original -> aligned uses ``R @ sigma_orig @ R.T``.
    """
    sig = np.asarray(sigma, dtype=np.float64)
    r = np.asarray(rotation, dtype=np.float64)
    if r.shape != (3, 3):
        raise ValueError(f"rotation must have shape (3, 3), got {r.shape}")
    if sig.ndim == 2 and sig.shape == (3, 3):
        return r @ sig @ r.T
    if sig.ndim != 3 or sig.shape[1:] != (3, 3):
        raise ValueError(f"sigma must have shape (natm, 3, 3) or (3, 3), got {sig.shape}")
    return np.einsum("ab,nbc,dc->nad", r, sig, r)


def reorthonormalize_dm0(prev_mf: Any, mol: Any):
    """Project a previous converged ``NativeRKS`` or ``NativeUKS`` density onto a new geometry's overlap.

    Re-orthonormalizes occupied MOs in the new overlap matrix via symmetric Lowdin orthogonalization
    (C_o -> C_o (C_o^T S C_o)^(-1/2)) so warm-start SCF converges in ~3-6 iterations.
    """
    if prev_mf is None or prev_mf.mol.nao != mol.nao or prev_mf.mol.natm != mol.natm:
        return None
    if getattr(prev_mf.mol, "spin", 0) != getattr(mol, "spin", 0):
        return None
    s = mol.intor_symmetric("int1e_ovlp")

    def _reorth_spin(c: np.ndarray, occ: np.ndarray, scale: float) -> np.ndarray:
        co = c[:, occ > 0]
        if co.shape[1] == 0:
            return np.zeros((mol.nao, mol.nao), dtype=np.float64)
        gram = co.T @ s @ co
        w, u = np.linalg.eigh(0.5 * (gram + gram.T))
        if np.min(w) <= 1e-10:
            return None
        co_orth = co @ (u / np.sqrt(w)[None, :]) @ u.T
        return scale * (co_orth @ co_orth.T)

    mo_coeff = prev_mf.mo_coeff
    mo_occ = prev_mf.mo_occ
    if isinstance(mo_coeff, tuple) or (isinstance(mo_coeff, np.ndarray) and mo_coeff.ndim == 3):
        dm_a = _reorth_spin(mo_coeff[0], mo_occ[0], 1.0)
        dm_b = _reorth_spin(mo_coeff[1], mo_occ[1], 1.0)
        if dm_a is None or dm_b is None:
            return None
        return (dm_a, dm_b)
    return _reorth_spin(mo_coeff, mo_occ, 2.0)


# =============================================================================
# NMR Referencing & Statistical Convergence Utilities
# =============================================================================

def bms_external_correction_ppm(
    chi_v_solv_si_1e6: float,
    chi_v_ref_si_1e6: float,
    geometry: str = "parallel",
) -> float:
    """Macroscopic Bulk Magnetic Susceptibility (BMS) chemical shift correction (Live & Chan 1970).

    For external coaxial referencing between a sample solvent of volume susceptibility
    ``chi_v_solv_si_1e6`` (in 10^-6 SI units, e.g. -9.032 for water) and a reference solvent
    ``chi_v_ref_si_1e6``:
      - ``geometry="parallel"`` (superconducting solenoid, cylinder || B0, kappa = 0):
        ``delta_BMS = +(1/3) * (chi_v_solv^SI - chi_v_ref^SI)`` in ppm.
      - ``geometry="perpendicular"`` (transverse electromagnet, cylinder perp B0, kappa = 1/2):
        ``delta_BMS = -(1/6) * (chi_v_solv^SI - chi_v_ref^SI)`` in ppm.

    Note: Internal referencing (TMS/DSS computed in the SAME solvent model) cancels spherical-cavity
    BMS identically and needs zero external correction.
    """
    geom = geometry.strip().lower()
    diff = float(chi_v_solv_si_1e6) - float(chi_v_ref_si_1e6)
    if geom in ("parallel", "superconducting", "solenoid"):
        return diff / 3.0
    if geom in ("perpendicular", "transverse", "electromagnet"):
        return -diff / 6.0
    raise ValueError(f"geometry must be 'parallel' or 'perpendicular', got {geometry!r}")


def internal_chemical_shift(sigma_solute_iso: np.ndarray, sigma_ref_iso: float) -> np.ndarray:
    """Convert isotropic shielding (ppm) to chemical shift delta = sigma_ref - sigma_solute (ppm)."""
    return float(sigma_ref_iso) - np.asarray(sigma_solute_iso, dtype=np.float64)


def block_average_sem(samples: np.ndarray, block_size: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Compute sample mean and block-averaged Standard Error of the Mean (SEM) along axis 0.

    Parameters
    ----------
    samples : (N_snap, ...) array_like
        Per-snapshot observables (e.g. isotropic shieldings in ppm).
    block_size : int, default 1
        Number of consecutive snapshots per independent block (Flyvbjerg & Petersen 1989).

    Returns
    -------
    (mean, sem) : tuple of ndarray
        Mean and SEM with shape ``samples.shape[1:]``. Returns NaN for SEM when fewer than 2 blocks.
    """
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[0] == 0:
        raise ValueError("samples must have non-empty leading snapshot dimension")
    n = arr.shape[0]
    bs = max(1, int(block_size))
    n_blocks = n // bs
    mean = np.mean(arr, axis=0)
    if n_blocks < 2:
        return mean, np.full_like(mean, np.nan, dtype=np.float64)
    trimmed = arr[: n_blocks * bs].reshape((n_blocks, bs) + arr.shape[1:])
    block_means = np.mean(trimmed, axis=1)
    var = np.var(block_means, axis=0, ddof=1)
    sem = np.sqrt(var / n_blocks)
    return mean, sem


def convergence_curve(samples: np.ndarray, block_size: int = 1) -> Dict[str, np.ndarray]:
    """Compute cumulative running mean, std, and block-averaged SEM vs snapshot count ``n = 1..N``."""
    arr = np.asarray(samples, dtype=np.float64)
    n = arr.shape[0]
    tail = arr.shape[1:]
    counts = np.arange(1, n + 1, dtype=np.int64)
    means = np.empty((n,) + tail, dtype=np.float64)
    stds = np.full((n,) + tail, np.nan, dtype=np.float64)
    sems = np.full((n,) + tail, np.nan, dtype=np.float64)
    for k in range(1, n + 1):
        sub = arr[:k]
        m, sem = block_average_sem(sub, block_size=block_size)
        means[k - 1] = m
        sems[k - 1] = sem
        if k >= 2:
            stds[k - 1] = np.std(sub, axis=0, ddof=1)
    return {"counts": counts, "mean": means, "std": stds, "sem": sems}


# =============================================================================
# Track 3A: PolarMacePolarizer (Bidirectional SCF <-> MACE-POLAR-1-M / -L)
# =============================================================================

def _make_padded_periodic_atoms(
    species: Sequence[str],
    positions_ang: np.ndarray,
    cell_ang: Optional[np.ndarray] = None,
    padding_ang: float = 16.0,
):
    """Construct a periodic ASE ``Atoms`` acceptable to ``loupmd.ForceField.evaluate``."""
    from ase import Atoms

    pos = np.asarray(positions_ang, dtype=np.float64)
    if cell_ang is not None:
        cell = np.asarray(cell_ang, dtype=np.float64)
        if cell.shape == (3,):
            cell = np.diag(cell)
        return Atoms(symbols=list(species), positions=pos, cell=cell, pbc=True)
    # Non-periodic solvent droplet: wrap in a sufficiently large periodic vacuum box (> 2*(r_max + skin))
    if len(pos) == 0:
        cell = np.eye(3) * max(20.0, float(padding_ang))
        return Atoms(symbols=[], positions=np.empty((0, 3)), cell=cell, pbc=True)
    span = np.ptp(pos, axis=0)
    box_len = np.maximum(span + 2.0 * float(padding_ang), 2.0 * float(padding_ang))
    # Keep caller coordinates unshifted (LoupMD wraps internally modulo cell, and
    # Mode B update_solvent_positions stays in the exact same coordinate frame).
    return Atoms(symbols=list(species), positions=pos.copy(), cell=np.diag(box_len), pbc=True)


def _is_monopole_only_polar_model(ff: Any) -> bool:
    """Detect MACE-POLAR-1-S (L=1, lmax=0, monopole-only with zero atomic dipoles)."""
    candidates = [
        getattr(ff, "label", None),
        getattr(ff, "name", None),
        str(getattr(ff, "path", "") or ""),
    ]
    for c in candidates:
        if not c:
            continue
        low = str(c).lower().replace("_", "-")
        if "polar1-s" in low or "polar-1-s" in low or low.endswith("-1-s.model") or low.endswith("-1-s.loup"):
            return True
    if getattr(ff, "monopole_only", False):
        return True
    return False


class PolarMacePolarizer:
    """Bidirectional self-consistent polarizer coupling LoupDFT SCF with LoupMD ``MACE-POLAR-1-M/-L``.

    Implements the locked ``Embedding(polarizer=...)`` callback contract:
      - ``sigmas_bohr = (1.5 / BOHR_TO_ANG, 3.0 / BOHR_TO_ANG)``
      - ``needs_hessian``: ``True`` in ``mode="variational"`` (or if ``compute_forces=True``)
      - ``set_last_hess(hess_phi_2s_au)``: supplies optional ``(N, 2, 6)`` QM potential Hessian
      - ``__call__(phi_qm_2s_au, grad_phi_qm_2s_au, dm_tot, is_final=False, hess_phi_qm_2s=None)``
        returns ``(charges_e, dipoles_e_bohr, e_pol_ha, fock_dphi_2s_au, fock_dgrad_2s_au)`` in a.u.
      - ``last_mm_forces_au()``: returns exact conservative MM forces ``(N, 3)`` in ``Ha/Bohr``
        (including Hellmann-Feynman, non-variational neural feature adjoint, and mean-potential
        gauge-subtraction chain-rule correction).

    Modes
    -----
    - ``mode="physical"`` (Mode A snapshot NMR): returns physical polarized multipoles
      ``(q_a, p_a)`` at ``sigma_d = 1.5 A``, ``e_pol = None`` (``Embedding`` computes direct
      interaction energy), and ``fock_dphi_2s = None, fock_dgrad_2s = None``.
    - ``mode="variational"`` (Mode B coupled QM/ML-MD NVE): returns complete
      ``e_pol = E_ML_with_ext`` (in Ha, zero double-counting) AND exact adjoints
      ``(fock_dphi_2s, fock_dgrad_2s)`` from ``ff.get_external_field_adjoint()`` so the Fock
      matrix satisfies ``dE_tot / dD = 0`` for exact energy conservation.

    Reference: Batatia et al., arXiv:2602.19411 (2026).
    """

    def __init__(
        self,
        force_field: Union[str, Any],
        solvent_atoms: Any = None,
        *,
        solvent_species: Optional[Sequence[str]] = None,
        solvent_positions_ang: Optional[np.ndarray] = None,
        solvent_cell_ang: Optional[np.ndarray] = None,
        mode: str = "physical",
        gauge_subtract_mean: bool = True,
        compute_forces: bool = False,
        allow_monopole_only: bool = False,
        sigmas_ang: Tuple[float, float] = POLAR_SIGMA_F_ANG,
        vacuum_padding_ang: float = 16.0,
        load_kwargs: Optional[Dict[str, Any]] = None,
    ):
        if mode not in ("physical", "variational"):
            raise ValueError(f"mode must be 'physical' or 'variational', got {mode!r}")
        if isinstance(force_field, str):
            import loupmd as lm  # strictly lazy import (MIT/GPL boundary)
            ff = lm.load(force_field, **(load_kwargs or {}))
        else:
            ff = force_field

        # Validate long-range PolarMACE and guard against monopole-only POLAR-1-S
        if hasattr(ff, "long_range") and not bool(ff.long_range):
            raise ValueError(
                f"PolarMacePolarizer requires a MACE-POLAR-1 model (polar1-m or polar1-l), "
                f"got non-long-range model {getattr(ff, 'name', ff)!r}."
            )
        if _is_monopole_only_polar_model(ff):
            msg = (
                "MACE-POLAR-1-S is monopole-only (lmax=0, atomic dipoles identically zero, zero "
                "electric-field response). Use 'polar1-m' or 'polar1-l' for polarizable QM/MACE."
            )
            if allow_monopole_only:
                warnings.warn(msg, UserWarning, stacklevel=2)
            else:
                raise ValueError(msg)

        for req_method in ("set_external_field", "clear_external_field", "evaluate",
                           "get_charges", "get_external_field_adjoint"):
            if not hasattr(ff, req_method):
                raise TypeError(
                    f"ForceField {ff!r} lacks required LoupMD external-field method {req_method!r}"
                )

        if solvent_atoms is not None:
            self.solvent_atoms = solvent_atoms.copy()
            if not all(self.solvent_atoms.pbc):
                self.solvent_atoms = _make_padded_periodic_atoms(
                    self.solvent_atoms.get_chemical_symbols(),
                    self.solvent_atoms.get_positions(),
                    cell_ang=solvent_cell_ang,
                    padding_ang=vacuum_padding_ang,
                )
        elif solvent_species is not None and solvent_positions_ang is not None:
            self.solvent_atoms = _make_padded_periodic_atoms(
                solvent_species,
                solvent_positions_ang,
                cell_ang=solvent_cell_ang,
                padding_ang=vacuum_padding_ang,
            )
        else:
            raise ValueError("Provide either solvent_atoms or (solvent_species, solvent_positions_ang)")

        self.ff = ff
        self.mode = mode
        self.gauge_subtract_mean = bool(gauge_subtract_mean)
        self.sigmas_ang = (float(sigmas_ang[0]), float(sigmas_ang[1]))
        self.sigmas_bohr = (
            self.sigmas_ang[0] / BOHR_TO_ANG,
            self.sigmas_ang[1] / BOHR_TO_ANG,
        )
        self.needs_hessian = bool(mode == "variational" or compute_forces)
        self._vacuum_padding_ang = float(vacuum_padding_ang)
        self._pending_hess_au: Optional[np.ndarray] = None

        # Cached state from most recent call
        self.n_calls: int = 0
        self.last_energy_ev: Optional[float] = None
        self.last_energy_ha: Optional[float] = None
        self.last_e_direct_ha: Optional[float] = None
        self.last_forces_ev_ang: Optional[np.ndarray] = None
        self._last_mm_forces_au: Optional[np.ndarray] = None
        self.last_charges_e: Optional[np.ndarray] = None
        self.last_dipoles_e_bohr: Optional[np.ndarray] = None
        self.last_dphi_au: Optional[np.ndarray] = None
        self.last_dgrad_au: Optional[np.ndarray] = None

    @property
    def recommended_conv_tol_ha(self) -> float:
        """FP32 MACE-POLAR-1 energy noise floor (Ha) for SCF |dE| convergence checks.

        MACE-POLAR-1 runs its message-passing GEMMs and reductions in FP32 SIMT
        (~1e-7 relative scatter across N_env solvent atoms), so |dE| plateaus near
        ~1e-8 Ha for 300+ solvent atoms even after the orbital commutator |[F, D]|
        has converged below 1e-8.
        """
        n = max(1, len(self.solvent_atoms))
        return max(1.0e-7, 2.0e-9 * float(n))

    def set_last_hess(self, hess_phi_2s_au: Optional[np.ndarray]) -> None:
        """Store ``(N, 2, 6)`` QM potential Hessian ``(xx, xy, xz, yy, yz, zz)`` in ``Ha/(e*Bohr^2)``."""
        if hess_phi_2s_au is None:
            self._pending_hess_au = None
        else:
            self._pending_hess_au = np.asarray(hess_phi_2s_au, dtype=np.float64)

    def update_solvent_positions(self, positions_ang: np.ndarray,
                                 cell_ang: Optional[np.ndarray] = None) -> None:
        """Update solvent atomic positions (Angstrom) in place for moving-solvent Mode B steps."""
        pos = np.asarray(positions_ang, dtype=np.float64)
        if pos.shape != (len(self.solvent_atoms), 3):
            raise ValueError(f"Expected positions shape {(len(self.solvent_atoms), 3)}, got {pos.shape}")
        self.solvent_atoms.set_positions(pos)
        if cell_ang is not None:
            cell = np.asarray(cell_ang, dtype=np.float64)
            if cell.shape == (3,):
                cell = np.diag(cell)
            self.solvent_atoms.set_cell(cell)
            self.solvent_atoms.set_pbc(True)

    def last_mm_forces_au(self) -> np.ndarray:
        """Return exact conservative MM forces ``(N, 3)`` in ``Ha/Bohr`` from the last evaluation."""
        if self._last_mm_forces_au is None:
            raise RuntimeError("PolarMacePolarizer has not been evaluated yet")
        return self._last_mm_forces_au.copy()

    def close(self) -> None:
        """Clear external field state on the underlying LoupMD ``ForceField``."""
        try:
            self.ff.clear_external_field()
        except Exception:
            pass

    def __enter__(self) -> "PolarMacePolarizer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __call__(
        self,
        phi_qm_2s_au: np.ndarray,
        grad_phi_qm_2s_au: np.ndarray,
        dm_tot: Optional[np.ndarray] = None,
        is_final: bool = False,
        hess_phi_qm_2s: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[float], Optional[np.ndarray], Optional[np.ndarray]]:
        """Evaluate ``MACE-POLAR-1`` under the inhomogeneous QM electrostatic field.

        Parameters
        ----------
        phi_qm_2s_au : (N, 2) ndarray
            Gaussian-convolved QM electrostatic potential (nuclear + electronic) at solvent atoms
            in ``Ha/e`` for probe widths ``sigmas_bohr`` (1.5 A, 3.0 A).
        grad_phi_qm_2s_au : (N, 2, 3) ndarray
            Spatial gradient ``grad_R phi_QM = -E_QM`` in ``Ha/(e*Bohr)``.
        dm_tot : ndarray, optional
            Current total QM density matrix (unused directly; part of locked protocol).
        is_final : bool, default False
            True on converged final SCF evaluation (forces/Hessian evaluation).
        hess_phi_qm_2s : (N, 2, 6) ndarray, optional
            Symmetric Hessian ``(xx, xy, xz, yy, yz, zz)`` of ``phi_QM`` in ``Ha/(e*Bohr^2)``.

        Returns
        -------
        (charges_e, dipoles_e_bohr, e_pol_ha, fock_dphi_2s_au, fock_dgrad_2s_au)
        """
        phi_au = np.asarray(phi_qm_2s_au, dtype=np.float64)
        grad_au = np.asarray(grad_phi_qm_2s_au, dtype=np.float64)
        n = len(self.solvent_atoms)
        if phi_au.shape != (n, 2):
            raise ValueError(f"phi_qm_2s_au must have shape {(n, 2)}, got {phi_au.shape}")
        if grad_au.shape != (n, 2, 3):
            raise ValueError(f"grad_phi_qm_2s_au must have shape {(n, 2, 3)}, got {grad_au.shape}")

        hess_au = hess_phi_qm_2s if hess_phi_qm_2s is not None else self._pending_hess_au
        if hess_au is not None:
            hess_au = np.asarray(hess_au, dtype=np.float64)
            if hess_au.shape != (n, 2, 6):
                raise ValueError(f"hess_phi_qm_2s must have shape {(n, 2, 6)}, got {hess_au.shape}")

        # 1. Convert atomic units (Ha, Bohr) -> LoupMD units (V, Angstrom)
        phi_v = phi_au * HA_TO_EV
        grad_v_a = grad_au * HA_BOHR_TO_EV_ANG
        hess_v_a2 = None if hess_au is None else hess_au * (HA_TO_EV / (BOHR_TO_ANG ** 2))

        # 2. Subtract mean potential per channel (gauge reference matching PolarLR k=0 convention)
        if self.gauge_subtract_mean and n > 0:
            phi_mean_v = np.mean(phi_v, axis=0, keepdims=True)  # (1, 2)
            phi_in_v = phi_v - phi_mean_v
        else:
            phi_mean_v = np.zeros((1, 2), dtype=np.float64)
            phi_in_v = phi_v

        # 3. Evaluate MACE-POLAR-1 with external field
        self.ff.set_external_field(phi_in_v, grad_v_a, hess_v_a2)
        e_ev_raw, f_ev_a_raw, _ = self.ff.evaluate(self.solvent_atoms)
        qp = _polar_multipoles(self.ff, n)
        dphi_raw_e, dgrad_raw_e_a = self.ff.get_external_field_adjoint()
        dphi_raw_e = np.asarray(dphi_raw_e, dtype=np.float64)
        dgrad_raw_e_a = np.asarray(dgrad_raw_e_a, dtype=np.float64)
        if dphi_raw_e.shape != (n, 2) or dgrad_raw_e_a.shape != (n, 2, 3):
            raise ValueError(f"expected external-field adjoints of shape {(n, 2)} and {(n, 2, 3)}")

        q_e = qp[:, 0].copy()
        p_e_a = qp[:, 1:4].copy()
        q_tot_solv = float(np.sum(q_e))

        # 4. Exact chain-rule correction for mean-potential gauge subtraction on energy, adjoint, and forces:
        #    E_tot(phi) = E_POLAR(phi - mean(phi)) + Q_solv * mean(phi_0)
        #    dE_tot/dphi_{a,s} = dphi_raw_{a,s} - mean_b(dphi_raw_{b,s}) + delta_{s,0} * Q_solv / N
        #    F_b^exact = F_b^POLAR + sum_s (mean_a(dphi_raw_{a,s}) - delta_{s,0} * Q_solv / N) * grad_phi_{b,s}
        e_total_ev = float(e_ev_raw)
        f_exact_ev_a = np.asarray(f_ev_a_raw, dtype=np.float64).copy()
        dphi_e = dphi_raw_e.copy()

        if self.gauge_subtract_mean and n > 0:
            e_total_ev += q_tot_solv * float(phi_mean_v[0, 0])
            dphi_mean = np.mean(dphi_raw_e, axis=0)  # (2,)
            dphi_e -= dphi_mean[None, :]
            dphi_e[:, 0] += q_tot_solv / float(n)
            f_exact_ev_a += (dphi_mean[0] - q_tot_solv / float(n)) * grad_v_a[:, 0, :]
            f_exact_ev_a += dphi_mean[1] * grad_v_a[:, 1, :]

        # 5. Convert back to atomic units (e, e*Bohr, Ha, Ha/Bohr)
        dipoles_e_bohr = p_e_a * ANG_TO_BOHR
        dphi_au = dphi_e  # eV / V == Ha / (Ha/e) == e
        dgrad_au = dgrad_raw_e_a * ANG_TO_BOHR  # e*A -> e*Bohr
        e_total_ha = e_total_ev * EV_TO_HA
        f_mm_au = f_exact_ev_a * EV_ANG_TO_HA_BOHR

        # Update cached diagnostics
        e_direct_ha = float(np.sum(q_e * phi_au[:, 0]) + np.sum(dipoles_e_bohr * grad_au[:, 0, :]))
        self.n_calls += 1
        self.last_energy_ev = e_total_ev
        self.last_energy_ha = e_total_ha
        self.last_e_direct_ha = e_direct_ha
        self.last_forces_ev_ang = f_exact_ev_a
        self._last_mm_forces_au = f_mm_au
        self.last_charges_e = q_e
        self.last_dipoles_e_bohr = dipoles_e_bohr
        self.last_dphi_au = dphi_au
        self.last_dgrad_au = dgrad_au

        if self.mode == "variational":
            return q_e, dipoles_e_bohr, e_total_ha, dphi_au, dgrad_au
        # mode == "physical": Embedding computes E_direct(q, p, sigma_0) and builds V_ext from (q, p)
        return q_e, dipoles_e_bohr, None, None, None


# =============================================================================
# Helper Builders for PySCF Mole, NativeRKS / NativeUKS, and Embedding
# =============================================================================

@lru_cache(maxsize=256)
def _load_basis(basis: str, el: str):
    from pyscf import gto
    try:
        return gto.basis.load(basis, el)
    except Exception:
        import basis_set_exchange as bse
        return gto.load(bse.get_basis(basis, elements=[el], fmt="nwchem"), el)


@lru_cache(maxsize=256)
def _load_ecp(basis: str, el: str):
    from pyscf import gto
    try:
        return gto.basis.load_ecp(basis, el)
    except Exception:
        try:
            import basis_set_exchange as bse
            return gto.basis.parse_ecp(bse.get_basis(basis, elements=[el], fmt="nwchem"), el)
        except Exception:
            return []


def _build_pyscf_mol(
    symbols: Sequence[str],
    positions_ang: np.ndarray,
    basis: str = "pcSseg-2",
    charge: int = 0,
    spin: int = 0,
):
    from pyscf import gto

    els = sorted(set(symbols))
    ecp = {el: e for el in els if (e := _load_ecp(basis, el))}
    pos = np.asarray(positions_ang, dtype=np.float64)
    return gto.M(
        atom=[(s, tuple(float(v) for v in p)) for s, p in zip(symbols, pos)],
        basis={el: _load_basis(basis, el) for el in els},
        ecp=ecp,
        charge=int(charge),
        spin=int(spin),
        unit="Angstrom",
        verbose=0,
    )


def _classical_charges_and_alphas(
    species: Sequence[str],
    charge_map: Optional[Dict[str, float]] = None,
    alpha_map: Optional[Dict[str, float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    cmap = charge_map or _DEFAULT_WATER_CHARGES
    amap = alpha_map or _DEFAULT_ISOTROPIC_ALPHA_BOHR3
    q = np.asarray([float(cmap.get(s, 0.0)) for s in species], dtype=np.float64)
    a = np.asarray([float(amap.get(s, 5.0)) for s in species], dtype=np.float64)
    return q, a


def _polar_multipoles(ff, n):
    qp = np.asarray(ff.get_charges(), dtype=np.float64)
    if qp.shape != (n, 4):
        raise ValueError(f"expected (q, px, py, pz) of shape {(n, 4)}, got {qp.shape}")
    return qp


def _oneshot_polar_mace_multipoles(
    ff: Any,
    species: Sequence[str],
    positions_ang: np.ndarray,
    cell_ang: Optional[np.ndarray] = None,
    padding_ang: float = 16.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate zero-field MACE-POLAR-1 once to obtain smeared solvent ``(charges_e, dipoles_e_bohr)``."""
    atoms = _make_padded_periodic_atoms(species, positions_ang, cell_ang=cell_ang, padding_ang=padding_ang)
    if hasattr(ff, "clear_external_field"):
        ff.clear_external_field()
    ff.evaluate(atoms)
    qp = _polar_multipoles(ff, len(species))
    return qp[:, 0].copy(), qp[:, 1:4].copy() * ANG_TO_BOHR


# =============================================================================
# Mode A: SnapshotNMRPipeline (Levels 0, 1, 2, 3A, 3B; RKS & UKS/pNMR; Sharded)
# =============================================================================

@dataclass
class SnapshotNMRConfig:
    """Configuration for Mode A explicit and semi-explicit snapshot GIAO / pNMR workflows."""

    level: str = "2"                      # "0", "1", "2", "3a", "3b"
    xc: str = "pbe0"
    basis: str = "pcSseg-2"
    auxbasis: str = "def2-universal-jkfit"
    grid_level: int = 3
    conv_tol: float = 1e-10
    conv_tol_grad: float = 1e-7
    charge: int = 0
    spin: int = 0                         # 2*S = n_alpha - n_beta (0 => NativeRKS, >0 => NativeUKS + pNMR)
    temperature_K: float = 298.15         # used for pNMR Curie shielding & MD thermostat
    g_tensor: Optional[np.ndarray] = None
    isotopes: Optional[Dict[str, str]] = None
    # Solvation & carving
    r_qm_shell: float = 0.0               # Angstrom; >0 promotes 1st solvation shell into QM core Q
    r_drop: Optional[float] = 15.0        # Angstrom; droplet cutoff for explicit embedding shell E
    outer_solvent: Optional[str] = "water"
    outer_method: str = "iefpcm"          # "cpcm" | "iefpcm" | "smd" | "ddcosmo" | "ddpcm"
    outer_eps: Optional[float] = None
    smearing_sigma_ang: float = POLAR_SIGMA_D_ANG  # Gaussian smearing width (Angstrom) for Level 2/3A MACE-POLAR-1
    classical_smearing_sigma_ang: Optional[float] = None  # Classical Level 2 / 3B smearing (None = bare 1/r)
    thole_a: float = 2.1304
    r_cut_ang: Optional[float] = None     # RI far-field split radius (Angstrom); None => auto
    # MACE models for Mode A MD and Level 2/3A electrostatics
    md_npt_model: str = "off24-medium"
    md_nvt_model: str = "off24-medium"
    polar_model: str = "polar1-m"
    use_kabsch_warmstart: bool = True
    classical_charge_map: Optional[Dict[str, float]] = None
    classical_alpha_map: Optional[Dict[str, float]] = None
    block_size: int = 1
    scf_options: Dict[str, Any] = field(default_factory=dict)
    # Exchange repulsion of the embedded solvent on the QM electrons (Levels 2, 3A, 3B): a local Gaussian wall
    # V(r) = sum_a A exp(-beta |r - R_a|^2) per solvent atom, {element: (A_Ha, beta_Bohr^-2)}; None = no wall.
    pauli_wall_map: Optional[Dict[str, Tuple[float, float]]] = None
    # Charge penetration (Levels 2 with MACE-POLAR, 3A): each solvent atom's MACE charge as a point nucleus
    # +Z_val plus a Gaussian electron cloud -(Z_val - q) (widths: split_cloud_sigma_bohr, or this override in A)
    # instead of one Gaussian of smearing_sigma_ang. The probe fields MACE-POLAR is fed are unchanged.
    charge_split: bool = False
    split_cloud_sigma_ang: Optional[Dict[str, float]] = None
    # Exchange repulsion from the embedded waters' frozen occupied orbitals (projector.py) instead of the fitted wall
    projector: bool = False
    # Outer continuum: "qm" = cavity on the QM atoms (the continuum overlaps the embedded waters and does not see
    # them); "droplet" = spheres of r_drop + outer_pad_ang on the solute atoms, polarized by the embedded multipoles too
    # "auto" = "droplet" where it is available (Levels 2 and 3A with r_drop, PCM methods), else "qm" with a warning
    outer_cavity: str = "auto"
    outer_pad_ang: float = 2.0
    # Whole periodic box of embedded solvent with Ewald electrostatics (periodic_images.py) and no continuum. Needs
    # every solvent molecule embedded (r_drop=None) and outer_solvent=None.
    periodic: bool = False
    projector_scale: float = 1.0
    projector_basis: Optional[str] = None   # None: the QM basis
    # Level 3A: converge the last SCF cycles with MACE-POLAR's multipoles held (see Embedding.freeze_polarizer)
    freeze_polarizer: bool = False
    # Continuum tolerance that follows the density change during the SCF (ImplicitSolvent.adaptive_tol)
    adaptive_pcm: bool = False
    # Net charges of ionic solvent molecules by formula (solvent_box.formula), e.g. {"H3O": 1, "ClO4": -1}
    solvent_charges: Optional[Dict[str, int]] = None
    # Waters within responsive_r_cut_ang of the solute respond to it with their frozen orbitals (responsive_water.py)
    # instead of acting as MACE-POLAR charges. Level 3A with charge_split and projector, closed shell, one GPU.
    responsive_water: bool = False
    responsive_r_cut_ang: float = 6.0 * 0.52917721092

    def _responsive_problem(self) -> Optional[str]:
        """What keeps responsive_water from working with these settings; None: nothing."""
        if str(self.level).lower() not in ("3a", "polar_mace", "mace_polar"):
            return "level must be '3a'"
        if not (self.charge_split and self.projector and self.projector_scale == 1.0 and self.pauli_wall_map is None):
            return "charge_split and an unscaled projector are needed"
        if self.xc.lower() not in ("pbe", "pbe0"):
            return "xc must be pbe or pbe0"
        if self.spin != 0:
            return "the solute must be closed-shell"
        if not self.scf_options.get("lagged_hooks"):
            return "scf_options needs lagged_hooks=True"
        if not self.freeze_polarizer:
            return "freeze_polarizer=True is needed"
        if len(str(self.scf_options.get("gpus") or "").strip("[]() ").split(",")) > 1:
            return "only one GPU is supported"
        return None

    @classmethod
    def preset(cls, name: str = "full_mace", solvent: str = "water", **overrides) -> "SnapshotNMRConfig":
        """A tested combination of settings by name; keyword arguments replace single fields.

        ``full_mace``: solute QM, all solvent within 8 A as MACE-POLAR multipoles with frozen-orbital repulsion,
        vacuum outside; waters near the solute respond to it with their orbitals (``responsive_water``, on where the
        other settings allow it). ``periodic``: without responding waters, the whole box and its images. ``hybrid``:
        8 A of solvent as in ``periodic`` plus a dielectric beyond the droplet. ``hbond_qm``: ``hybrid`` with the solvent molecules within 2.1 A of the solute
        in the QM region. ``reference``: the same with 2.5 A, the level the others were compared against.

        ``solvent`` names the dielectric (any entry of ``solvation.SOLVENT_DB``); the explicit molecules are whatever
        the frames contain. Errors against ``reference`` are known for water only."""
        base = dict(level="3a", xc="pbe0", basis="pcSseg-1", r_drop=8.0, outer_solvent=None, charge_split=True,
                    projector=True, freeze_polarizer=True, use_kabsch_warmstart=False,
                    scf_options={"lagged_hooks": True, "coarse_grid_level": 0, "coarse_switch": 1e-2,
                                 "single_switch": 1e-4})
        from .solvation import resolve_solvent
        resolve_solvent(solvent)
        dielectric = dict(outer_solvent=solvent, outer_method="iefpcm", outer_cavity="droplet", adaptive_pcm=True)
        extra = {"full_mace": {}, "periodic": dict(r_drop=None, periodic=True), "hybrid": dielectric,
                 "hbond_qm": dict(dielectric, r_qm_shell=2.1), "reference": dict(dielectric, r_qm_shell=2.5)}
        if name not in extra:
            raise ValueError(f"unknown preset {name!r}; available: {', '.join(extra)}")
        cfg = cls(**{**base, **extra[name], **overrides})
        if name == "full_mace" and "responsive_water" not in overrides:
            cfg.responsive_water = cfg._responsive_problem() is None
        return cfg


class SnapshotNMRPipeline:
    """Mode A production workflow: LoupMD explicit-solvent sampling -> LoupDFT solvated GIAO/pNMR.

    Supports:
      - Levels 0 (implicit continuum), 1 (cluster + continuum), 2 (electrostatic embedding from
        MACE-POLAR-1 or classical charges + optional outer continuum), 3A (self-consistent
        ``PolarMacePolarizer``), and 3B (variational Thole polarizable embedding).
      - Closed-shell (``NativeRKS`` + ``giao_shielding``) and open-shell (``NativeUKS`` +
        ``pnmr_shielding``).
      - Kabsch alignment with warm-start density reuse and tensor back-rotation.
      - Internal BMS-canceling referencing (TMS / DSS in matched solvent model).
      - Multi-workstation sharding (``shard_idx``, ``num_shards``) + live SEM convergence logging.
    """

    def __init__(self, config: Optional[SnapshotNMRConfig] = None, *, polar_ff: Any = None):
        self.config = config or SnapshotNMRConfig()
        if self.config.responsive_water and self.config._responsive_problem():
            raise ValueError(f"responsive_water: {self.config._responsive_problem()}")
        lvl = str(self.config.level).strip().lower()
        aliases = {
            "0": "0", "implicit": "0",
            "1": "1", "mechanical": "1", "cluster": "1",
            "2": "2", "ee": "2", "electrostatic": "2",
            "3a": "3a", "polar_mace": "3a", "mace_polar": "3a",
            "3b": "3b", "thole": "3b", "pe": "3b",
        }
        if lvl not in aliases:
            raise ValueError(f"Unknown coupling level {self.config.level!r}; expected one of 0, 1, 2, 3a, 3b")
        self.level = aliases[lvl]
        self._polar_ff = polar_ff

    def _get_polar_ff(self, solvent_charge):
        if self._polar_ff is None:
            import loupmd as lm  # strictly lazy import
            # Set the charge of the *solvent* model only for explicitly declared ions.
            # Do not silently charge water to cancel an ionic solute. Exported models
            # may have a baked-in charge, so check the returned multipoles as well.
            opts = {"charge": int(solvent_charge)} if solvent_charge else {}
            self._polar_ff = lm.load(self.config.polar_model, **opts)
        return self._polar_ff

    def generate_snapshots(
        self,
        initial_atoms: Any,
        *,
        npt_equil_ps: float = 20.0,
        nvt_prod_ps: float = 100.0,
        dt_fs: float = 1.0,
        sample_interval_ps: float = 1.0,
        pressure_bar: float = 1.0,
        tdamp_fs: float = 100.0,
        pdamp_fs: float = 1000.0,
        friction_per_fs: float = 0.01,
        relax_first: bool = True,
        seed: int = 1,
        work_dir: Optional[Union[str, Path]] = None,
        npt_model: Optional[str] = None,
        nvt_model: Optional[str] = None,
        nvt_equil_ps: float = 0.0,
    ) -> List[Any]:
        """Drive LoupMD two-stage MD: NPT equilibration (OFF24/OMOL-0) -> NVT production -> snapshots.

        Remember: ``MACE-POLAR-1`` refuses NPT barostats in LoupMD (``PolarLR::set_cell`` runs
        outside CUDA graph capture), so NPT equilibration uses ``md_npt_model`` (default
        ``off24-medium``) followed by NVT production with ``md_nvt_model`` (``off24-medium`` or
        ``polar1-m``).
        """
        import loupmd as lm  # strictly lazy import

        atoms = initial_atoms.copy()
        if not all(atoms.pbc):
            raise ValueError("generate_snapshots requires a 3D periodic ASE Atoms cell (pbc=True)")

        T = float(self.config.temperature_K)
        pressure_gpa = float(pressure_bar) * 1.0e-4  # 1 bar = 1e-4 GPa
        npt_m = npt_model or self.config.md_npt_model
        nvt_m = nvt_model or self.config.md_nvt_model
        out_root = Path(work_dir) if work_dir is not None else None

        # Draw Maxwell-Boltzmann initial velocities if starting from rest (needed for deterministic MTK)
        if float(atoms.get_kinetic_energy()) < 1e-12 and T > 0.0:
            from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
            MaxwellBoltzmannDistribution(atoms, temperature_K=T, rng=np.random.default_rng(seed))
            Stationary(atoms)

        # Stage 1: NPT equilibration
        npt_steps = max(0, int(round((npt_equil_ps * 1000.0) / dt_fs)))
        if npt_steps > 0:
            ff_npt = lm.load(npt_m)
            if hasattr(lm.integrators, "MTK"):
                npt_int = lm.integrators.MTK(
                    timestep_fs=dt_fs,
                    temperature_K=T,
                    pressure_GPa=pressure_gpa,
                    tdamp_fs=float(tdamp_fs),
                    pdamp_fs=float(pdamp_fs),
                )
            elif hasattr(lm.integrators, "LangevinBAOAB"):
                npt_int = lm.integrators.LangevinBAOAB(
                    timestep_fs=dt_fs,
                    temperature_K=T,
                    friction_per_fs=float(friction_per_fs),
                    pressure_GPa=pressure_gpa,
                )
            else:
                npt_int = lm.integrators.Langevin(
                    timestep_fs=dt_fs, temperature_K=T, friction_per_fs=float(friction_per_fs)
                )
            npt_out = lm.Output(str(out_root / "npt")) if out_root is not None else None
            sim_npt = lm.Simulation(atoms, ff_npt, integrator=npt_int, output=npt_out, seed=seed)
            try:
                if relax_first and hasattr(sim_npt, "relax"):
                    sim_npt.relax(fmax=0.25, steps=100)
                sim_npt.run(npt_steps)
                atoms = sim_npt.atoms.copy() if hasattr(sim_npt, "atoms") else atoms
            finally:
                if hasattr(sim_npt, "close"):
                    sim_npt.close()

        # Stage 2: NVT production with periodic snapshot extraction
        ff_nvt = lm.load(nvt_m)
        if hasattr(lm.integrators, "BAOAB"):
            nvt_int = lm.integrators.BAOAB(
                timestep_fs=dt_fs, temperature_K=T, friction_per_fs=float(friction_per_fs)
            )
        else:
            nvt_int = lm.integrators.Langevin(
                timestep_fs=dt_fs, temperature_K=T, friction_per_fs=float(friction_per_fs)
            )
        n_samples = max(1, int(round(nvt_prod_ps / sample_interval_ps)))
        steps_per_sample = max(1, int(round((sample_interval_ps * 1000.0) / dt_fs)))
        nvt_out = lm.Output(str(out_root / "nvt")) if out_root is not None else None
        sim_nvt = lm.Simulation(atoms, ff_nvt, integrator=nvt_int, output=nvt_out, seed=seed + 1)

        snapshots: List[Any] = []
        try:
            # NVT-only protocols (npt_equil_ps = 0, e.g. MACE-POLAR-1, which refuses barostats): relax the packed
            # box here instead of in the NPT stage, then equilibrate for nvt_equil_ps without keeping frames.
            if npt_steps == 0 and relax_first and hasattr(sim_nvt, "relax"):
                sim_nvt.relax(fmax=0.25, steps=100)
            equil_steps = max(0, int(round((float(nvt_equil_ps) * 1000.0) / dt_fs)))
            if equil_steps > 0:
                sim_nvt.run(equil_steps)
            for _ in range(n_samples):
                sim_nvt.run(steps_per_sample)
                frame = sim_nvt.atoms.copy() if hasattr(sim_nvt, "atoms") else atoms.copy()
                snapshots.append(frame)
        finally:
            if hasattr(sim_nvt, "close"):
                sim_nvt.close()
        return snapshots

    def _build_solvent_and_embedding(self, droplet: CarvedDroplet):
        from .solvation import Embedding, ImplicitSolvent

        cfg = self.config
        solvent_obj = None
        if self.level == "0" or (cfg.outer_solvent and droplet.needs_outer_continuum):
            if cfg.outer_solvent or cfg.outer_eps is not None:
                solvent_obj = ImplicitSolvent(
                    method=cfg.outer_method,
                    solvent=cfg.outer_solvent or "water",
                    eps=cfg.outer_eps,
                )

        net = 0
        if cfg.solvent_charges and len(droplet.emb_indices) > 0:
            from .solvent_box import formula
            sp = np.asarray(droplet.emb_species)
            net = sum(cfg.solvent_charges.get(formula(sp[droplet.emb_mol_ids == m]), 0)
                      for m in np.unique(droplet.emb_mol_ids))
            if net and not cfg.periodic:
                raise ValueError(f"the embedded solvent has net charge {net:+d}: the carving separated ion pairs. "
                                 "Use the periodic preset, which keeps the whole neutral box")
            if cfg.periodic and self._polar_ff is None and (self.level == "3a" or
                    (self.level == "2" and cfg.classical_charge_map is None)):
                from .periodic_images import _require_neutral
                _require_neutral(cfg.charge, net)
        emb_obj = None
        polarizer_obj = None
        if self.level in ("2", "3a", "3b") and len(droplet.emb_indices) > 0:
            coords_bohr = droplet.emb_positions * ANG_TO_BOHR
            r_cut_bohr = None if cfg.r_cut_ang is None else float(cfg.r_cut_ang) * ANG_TO_BOHR
            sigma_bohr = float(cfg.smearing_sigma_ang) * ANG_TO_BOHR
            wall = _pauli_wall_arrays(droplet.emb_species, cfg.pauli_wall_map)
            classical = self.level == "3b" or (self.level == "2" and cfg.classical_charge_map is not None)
            if cfg.charge_split and classical:
                raise ValueError("charge_split applies to MACE-POLAR charges (Level 2 without classical_charge_map, "
                                 "or 3A), not to classical point charges")
            split = _split_params(droplet.emb_species, cfg.split_cloud_sigma_ang) if cfg.charge_split else None

            if self.level == "2":
                if cfg.classical_charge_map is not None:
                    q_e, _ = _classical_charges_and_alphas(droplet.emb_species, cfg.classical_charge_map)
                    dip_bohr = None
                    sig_l2 = (
                        None if cfg.classical_smearing_sigma_ang is None
                        else float(cfg.classical_smearing_sigma_ang) * ANG_TO_BOHR
                    )
                else:
                    ff = self._get_polar_ff(net)
                    q_e, dip_bohr = _oneshot_polar_mace_multipoles(
                        ff, droplet.emb_species, droplet.emb_positions, cell_ang=droplet.cell if cfg.periodic else None
                    )
                    sig_l2 = sigma_bohr
                if cfg.periodic:
                    from .periodic_images import _require_neutral
                    _require_neutral(cfg.charge, q_e)
                if split is not None:
                    from .solvation import split_sites
                    c2, q2, p2, z2 = split_sites(coords_bohr, q_e, dip_bohr, split[0], cloud_sigma=split[1])
                    wall2 = None if wall is None else {       # the wall sits on the nucleus sites only
                        "amplitudes": np.concatenate([wall["amplitudes"], np.zeros(len(q_e))]),
                        "exponents": np.concatenate([wall["exponents"], np.ones(len(q_e))]),
                    }
                    emb_obj = Embedding(coords=c2, charges=q2, dipoles=p2, alphas=z2, r_cut=r_cut_bohr,
                                        pauli_wall=wall2)
                else:
                    emb_obj = Embedding(
                        coords=coords_bohr,
                        charges=q_e,
                        dipoles=dip_bohr,
                        smearing_sigma=sig_l2,
                        r_cut=r_cut_bohr,
                        pauli_wall=wall,
                    )
            elif self.level == "3a":
                ff = self._get_polar_ff(net)
                polarizer_obj = PolarMacePolarizer(
                    ff,
                    solvent_species=droplet.emb_species,
                    solvent_positions_ang=droplet.emb_positions,
                    mode="physical",
                    solvent_cell_ang=droplet.cell if cfg.periodic else None,
                )
                # Width of the Gaussians that carry MACE-POLAR-1's (q, p) into the Fock matrix. The default is the
                # model's own density width (1.5 A); at a first-shell H-bond (1.9-2.0 A) that smearing leaves
                # under ~10% of the point-charge field at the solute, so narrower widths are worth testing
                # against a QM first shell (r_qm_shell). The probe fields fed to the model keep sigmas_bohr.
                emb_obj = Embedding(
                    coords=coords_bohr,
                    polarizer=polarizer_obj,
                    smearing_sigma=sigma_bohr if split is None else None,
                    r_cut=r_cut_bohr,
                    pauli_wall=wall,
                    split=split,
                    freeze_polarizer=cfg.freeze_polarizer,
                )
            elif self.level == "3b":
                q_e, alpha_bohr3 = _classical_charges_and_alphas(
                    droplet.emb_species, cfg.classical_charge_map, cfg.classical_alpha_map
                )
                sig_3b = (
                    None if cfg.classical_smearing_sigma_ang is None
                    else float(cfg.classical_smearing_sigma_ang) * ANG_TO_BOHR
                )
                emb_obj = Embedding(
                    coords=coords_bohr,
                    charges=q_e,
                    polarizabilities=alpha_bohr3,
                    thole_a=cfg.thole_a,
                    mol_ids=droplet.emb_mol_ids,
                    smearing_sigma=sig_3b,
                    r_cut=r_cut_bohr,
                    pauli_wall=wall,
                )
            if cfg.projector:
                from .projector import solvent_projector, water_projector
                if wall is not None:
                    raise ValueError("projector and pauli_wall_map both model exchange repulsion; give one")
                kw = dict(xc=cfg.xc, basis=cfg.projector_basis or cfg.basis, scale=cfg.projector_scale)
                _, first = np.unique(droplet.emb_mol_ids, return_index=True)
                sizes = np.diff(np.append(np.sort(first), len(droplet.emb_species)))
                if np.all(sizes == 3) and sorted(set(droplet.emb_species)) == ["H", "O"]:
                    pair = water_projector(droplet.emb_species, coords_bohr, droplet.emb_mol_ids, **kw)
                else:
                    pair = solvent_projector(droplet.emb_species, coords_bohr, droplet.emb_mol_ids,
                                             charges=cfg.solvent_charges,
                                             near=np.asarray(droplet.qm_positions) * ANG_TO_BOHR, **kw)
                emb_obj.projector, emb_obj._proj_index = pair
                waters = getattr(pair[0], "parts", [pair[0]])[0]
                if cfg.responsive_water and waters is not None and waters.template is None:
                    from .responsive_water import ResponsiveWaters
                    emb_obj.attach_responsive(ResponsiveWaters(
                        waters.coords, pair[1][:waters.coords.size // 3], xc=cfg.xc, basis=kw["basis"],
                        r_cut=cfg.responsive_r_cut_ang * ANG_TO_BOHR))
        if cfg.periodic:
            from .periodic_images import PeriodicImages
            if self.level not in ("2", "3a") or emb_obj is None or droplet.cell is None:
                raise ValueError("periodic=True needs embedded solvent (Level 2 or 3A) and a cell")
            if solvent_obj is not None or droplet.n_outer_mols or droplet.n_qm_solvent_mols:
                raise ValueError("periodic=True needs r_drop=None, no QM solvent shell and no outer continuum")
            emb_obj.images = PeriodicImages(droplet.cell * ANG_TO_BOHR)
        cavity, why = cfg.outer_cavity, "'droplet' starts it at the droplet's edge"
        if cavity not in ("auto", "qm", "droplet"):
            raise ValueError(f"outer_cavity must be 'auto', 'qm' or 'droplet', got {cavity!r}")
        if cavity == "auto":
            missing = [reason for bad, reason in (
                (cfg.r_drop is None, "r_drop is not set"),
                (self.level == "3b", "Level 3B does not support it"),
                ("".join(filter(str.isalpha, cfg.outer_method.lower())) not in ImplicitSolvent._PCM_METHODS,
                 f"{cfg.outer_method} does not support it")) if bad]
            cavity = "qm" if missing else "droplet"
            why = f"the 'droplet' cavity is not available here: {'; '.join(missing)}"
        if cavity == "droplet" and solvent_obj is not None and emb_obj is not None:
            if cfg.r_drop is None:
                raise ValueError("outer_cavity='droplet' needs r_drop")
            centers = np.asarray(droplet.qm_positions)[:len(droplet.solute_indices)] * ANG_TO_BOHR
            solvent_obj = ImplicitSolvent(
                method=cfg.outer_method, solvent=cfg.outer_solvent or "water", eps=cfg.outer_eps, embedding=emb_obj,
                cavity=(centers, np.full(len(centers), (cfg.r_drop + cfg.outer_pad_ang) * ANG_TO_BOHR)))
        elif solvent_obj is not None and emb_obj is not None:
            warnings.warn(f"the outer continuum overlaps the embedded solvent (cavity on the QM atoms); {why}",
                          stacklevel=3)
        if solvent_obj is not None and cfg.adaptive_pcm:
            solvent_obj.adaptive_tol = True
        return solvent_obj, emb_obj, polarizer_obj

    def evaluate_snapshot(
        self,
        droplet: CarvedDroplet,
        *,
        ref_solute_coords: Optional[np.ndarray] = None,
        prev_mf: Any = None,
    ) -> Tuple[Dict[str, Any], Any]:
        """Run solvated SCF + GIAO (or UKS pNMR) on a single ``CarvedDroplet``."""
        from .gto_scf import NativeRKS, NativeUKS
        from .molecular_nmr import giao_shielding, pnmr_shielding

        cfg = self.config
        t0 = time.perf_counter()
        n_solute = len(droplet.solute_indices)
        qm_pos = droplet.qm_positions.copy()
        emb_pos = droplet.emb_positions.copy()

        # Optional Kabsch alignment onto reference solute frame for warm-start density reuse
        rot = np.eye(3, dtype=np.float64)
        kabsch_rmsd = 0.0
        if cfg.use_kabsch_warmstart and ref_solute_coords is not None:
            kb = kabsch_align(qm_pos[:n_solute], ref_solute_coords)
            rot = kb.rotation
            kabsch_rmsd = kb.rmsd
            qm_pos = qm_pos @ rot.T + kb.translation[None, :]
            if len(emb_pos) > 0:
                emb_pos = emb_pos @ rot.T + kb.translation[None, :]

        aligned_droplet = replace(droplet, qm_positions=qm_pos, emb_positions=emb_pos,
                                  cell=None if droplet.cell is None else np.asarray(droplet.cell) @ rot.T)

        mol = _build_pyscf_mol(
            aligned_droplet.qm_species,
            aligned_droplet.qm_positions,
            basis=cfg.basis,
            charge=cfg.charge,
            spin=cfg.spin,
        )
        solvent_obj, emb_obj, polarizer_obj = self._build_solvent_and_embedding(aligned_droplet)

        opts = dict(
            xc=cfg.xc,
            auxbasis=cfg.auxbasis,
            grid_level=cfg.grid_level,
            conv_tol=cfg.conv_tol,
            conv_tol_grad=cfg.conv_tol_grad,
            solvent=solvent_obj,
            embedding=emb_obj,
        )
        opts.update(cfg.scf_options)
        mf = NativeUKS(mol, **opts) if cfg.spin != 0 else NativeRKS(mol, **opts)

        mf._purpose = "nmr"
        responsive = getattr(emb_obj, "responsive", None)
        dm0 = reorthonormalize_dm0(prev_mf, mol) if cfg.use_kabsch_warmstart else None
        try:
            if responsive is not None:
                responsive.reserve(mol, mf.gpus[0] if mf.gpus else "")
            e_tot = float(mf.kernel(dm0=dm0))
            if not mf.converged:
                raise RuntimeError(f"SCF failed to converge in {getattr(mf, 'cycles', '?')} cycles")

            if cfg.spin != 0:
                pnmr = pnmr_shielding(
                    mf,
                    temperature=cfg.temperature_K,
                    g_tensor=cfg.g_tensor,
                    isotopes=cfg.isotopes,
                )
                # Rotate solute shielding tensors back from Kabsch-aligned frame to original droplet frame
                sigma_orb = rotate_shielding_tensors(pnmr["sigma_orb"][:n_solute], rot.T)
                sigma_fc = rotate_shielding_tensors(pnmr["sigma_fc"][:n_solute], rot.T)
                sigma_sd = rotate_shielding_tensors(pnmr["sigma_sd"][:n_solute], rot.T)
                sigma_tot = rotate_shielding_tensors(pnmr["sigma_total"][:n_solute], rot.T)
                iso = np.trace(sigma_tot, axis1=1, axis2=2) / 3.0
                record: Dict[str, Any] = {
                    "e_tot_ha": e_tot,
                    "converged": bool(mf.converged),
                    "scf_cycles": int(getattr(mf, "cycles", 0)),
                    "kabsch_rmsd_ang": kabsch_rmsd,
                    "n_qm_atoms": int(mol.natm),
                    "n_emb_atoms": int(len(droplet.emb_indices)),
                    "sigma_tensor": sigma_tot,
                    "sigma_iso": iso,
                    "sigma_orb": sigma_orb,
                    "sigma_fc": sigma_fc,
                    "sigma_sd": sigma_sd,
                    "a_fc_mhz": np.asarray(pnmr["a_fc_mhz"][:n_solute], dtype=np.float64),
                    "a_sd_mhz": rotate_shielding_tensors(pnmr["a_sd_mhz"][:n_solute], rot.T),
                    "wall_s": time.perf_counter() - t0,
                }
            else:
                sigma_all = giao_shielding(mf)
                sigma_sol = rotate_shielding_tensors(sigma_all[:n_solute], rot.T)
                iso = np.trace(sigma_sol, axis1=1, axis2=2) / 3.0
                record = {
                    "e_tot_ha": e_tot,
                    "converged": bool(mf.converged),
                    "scf_cycles": int(getattr(mf, "cycles", 0)),
                    "kabsch_rmsd_ang": kabsch_rmsd,
                    "n_qm_atoms": int(mol.natm),
                    "n_emb_atoms": int(len(droplet.emb_indices)),
                    "sigma_tensor": sigma_sol,
                    "sigma_iso": iso,
                    "wall_s": time.perf_counter() - t0,
                }
        finally:
            if polarizer_obj is not None:
                polarizer_obj.close()
            if responsive is not None:
                responsive.close()
            mf.close()
            if solvent_obj is not None and hasattr(solvent_obj, "close"):
                solvent_obj.close()

        return record, mf

    def run_frame(self, positions, cell, symbols, mol_ids, qm_mol_ids: Sequence[int] = (0,)) -> Dict[str, Any]:
        """Shieldings of the solute (molecules ``qm_mol_ids``) in one frame: positions in Angstrom, cell (3, 3) or None.

        Carves the frame with the config's ``r_qm_shell`` and ``r_drop`` and runs ``evaluate_snapshot``. The record
        (``sigma_iso``, ``sigma_tensor``, ``e_tot_ha``, ``wall_s``, ...) also has ``solute_symbols`` and
        ``solute_indices``, the atoms in the order of the shieldings."""
        cfg = self.config
        droplet = unwrap_and_carve_droplet(positions=positions, cell=cell, species=symbols, mol_ids=mol_ids,
                                           qm_mol_ids=qm_mol_ids, r_qm_shell=cfg.r_qm_shell, r_drop=cfg.r_drop)
        record, _ = self.evaluate_snapshot(droplet)
        n = len(droplet.solute_indices)
        record.update(solute_symbols=list(droplet.qm_species[:n]), solute_indices=np.asarray(droplet.solute_indices))
        return record

    def compute_reference_shielding(
        self,
        ref_symbols: Sequence[str],
        ref_positions_ang: np.ndarray,
        *,
        ref_charge: int = 0,
    ) -> Dict[str, Any]:
        """Compute BMS-canceling internal reference (e.g. TMS/DSS) in matched solvent model."""
        from .gto_scf import NativeRKS
        from .molecular_nmr import giao_shielding
        from .solvation import ImplicitSolvent

        cfg = self.config
        mol = _build_pyscf_mol(ref_symbols, ref_positions_ang, basis=cfg.basis, charge=ref_charge, spin=0)
        solv = None
        if cfg.outer_solvent or cfg.outer_eps is not None:
            solv = ImplicitSolvent(
                method=cfg.outer_method,
                solvent=cfg.outer_solvent or "water",
                eps=cfg.outer_eps,
            )
        mf = NativeRKS(
            mol,
            xc=cfg.xc,
            auxbasis=cfg.auxbasis,
            grid_level=cfg.grid_level,
            conv_tol=cfg.conv_tol,
            conv_tol_grad=cfg.conv_tol_grad,
            solvent=solv,
            **cfg.scf_options,
        )
        try:
            mf.kernel()
            sigma = giao_shielding(mf)
            iso = np.trace(sigma, axis1=1, axis2=2) / 3.0
        finally:
            mf.close()

        by_el: Dict[str, float] = {}
        for el in sorted(set(ref_symbols)):
            idx = [i for i, s in enumerate(ref_symbols) if s == el]
            by_el[el] = float(np.mean(iso[idx]))
        return {"sigma_tensor": sigma, "sigma_iso": iso, "by_element": by_el}

    def run_on_frames(
        self,
        frames: Union[str, Path, Sequence[Any]],
        mol_ids: Sequence[int],
        qm_mol_ids: Sequence[int] = (0,),
        *,
        shard_idx: int = 0,
        num_shards: int = 1,
        output_dir: Optional[Union[str, Path]] = None,
        ref_by_element: Optional[Dict[str, float]] = None,
        progress_cb: Optional[Callable[[int, int, Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """Run Mode A snapshot NMR over a list of ASE ``Atoms`` or an ASE ``.traj`` path.

        Supports multi-workstation sharding via ``shard_idx`` in ``0 .. num_shards - 1``.
        Writes live JSON + CSV convergence summaries when ``output_dir`` is provided.
        """
        if num_shards < 1 or not (0 <= shard_idx < num_shards):
            raise ValueError(f"Invalid shard ({shard_idx}/{num_shards})")

        if isinstance(frames, (str, Path)):
            from ase.io import read
            frame_list = list(read(str(frames), index=":"))
        else:
            frame_list = list(frames)

        selected_indices = list(range(shard_idx, len(frame_list), num_shards))
        if not selected_indices:
            raise ValueError(f"Shard {shard_idx}/{num_shards} received 0 frames out of {len(frame_list)}")

        cfg = self.config
        records: List[Dict[str, Any]] = []
        iso_samples: List[np.ndarray] = []
        tensor_samples: List[np.ndarray] = []
        solute_symbols: Optional[List[str]] = None
        ref_solute_coords: Optional[np.ndarray] = None
        prev_mf = None
        prev_qm_mol_ids: Optional[Tuple[int, ...]] = None

        for local_i, global_idx in enumerate(selected_indices):
            atoms = frame_list[global_idx]
            cell = atoms.cell.array if all(atoms.pbc) else None
            mids = atoms.arrays["mol_id"] if "mol_id" in atoms.arrays else mol_ids
            droplet = unwrap_and_carve_droplet(
                positions=atoms.get_positions(),
                cell=cell,
                species=atoms.get_chemical_symbols(),
                mol_ids=mids,
                qm_mol_ids=qm_mol_ids,
                r_qm_shell=cfg.r_qm_shell,
                r_drop=cfg.r_drop,
                masses=atoms.get_masses(),
            )
            if ref_solute_coords is None:
                n_sol = len(droplet.solute_indices)
                ref_solute_coords = droplet.qm_positions[:n_sol].copy()
                solute_symbols = droplet.qm_species[:n_sol]

            cur_qm_mids = tuple(int(m) for m in droplet.qm_mol_ids)
            warm_mf = prev_mf if cur_qm_mids == prev_qm_mol_ids else None
            rec, mf = self.evaluate_snapshot(
                droplet,
                ref_solute_coords=ref_solute_coords,
                prev_mf=warm_mf,
            )
            rec["frame_index"] = int(global_idx)
            prev_mf = mf
            prev_qm_mol_ids = cur_qm_mids
            records.append(rec)
            iso_samples.append(rec["sigma_iso"])
            tensor_samples.append(rec["sigma_tensor"])

            if progress_cb is not None:
                progress_cb(local_i + 1, len(selected_indices), rec)

        iso_arr = np.stack(iso_samples, axis=0)        # (N_snap, N_solute)
        tensor_arr = np.stack(tensor_samples, axis=0)  # (N_snap, N_solute, 3, 3)
        curve = convergence_curve(iso_arr, block_size=cfg.block_size)
        mean_iso, sem_iso = block_average_sem(iso_arr, block_size=cfg.block_size)
        mean_tensor = np.mean(tensor_arr, axis=0)

        shifts_ppm = None
        if ref_by_element is not None and solute_symbols is not None:
            shifts_ppm = np.asarray(
                [
                    internal_chemical_shift(mean_iso[i], ref_by_element[s])
                    if s in ref_by_element else np.nan
                    for i, s in enumerate(solute_symbols)
                ],
                dtype=np.float64,
            )

        summary: Dict[str, Any] = {
            "level": self.level,
            "xc": cfg.xc,
            "basis": cfg.basis,
            "spin": cfg.spin,
            "shard_idx": shard_idx,
            "num_shards": num_shards,
            "frame_indices": selected_indices,
            "n_snapshots": len(selected_indices),
            "solute_symbols": solute_symbols or [],
            "sigma_iso_samples": iso_arr,
            "sigma_iso_mean": mean_iso,
            "sigma_iso_sem": sem_iso,
            "sigma_tensor_mean": mean_tensor,
            "chemical_shifts_ppm": shifts_ppm,
            "convergence": curve,
            "per_snapshot": records,
        }

        if output_dir is not None:
            self._write_outputs(Path(output_dir), summary)

        return summary

    def _write_outputs(self, out_dir: Path, summary: Dict[str, Any]) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = f"shard_{summary['shard_idx']}_of_{summary['num_shards']}"

        # JSON output (arrays converted to lists)
        json_payload = {
            "level": summary["level"],
            "xc": summary["xc"],
            "basis": summary["basis"],
            "spin": summary["spin"],
            "shard_idx": summary["shard_idx"],
            "num_shards": summary["num_shards"],
            "frame_indices": summary["frame_indices"],
            "n_snapshots": summary["n_snapshots"],
            "solute_symbols": summary["solute_symbols"],
            "sigma_iso_samples": summary["sigma_iso_samples"].tolist(),
            "sigma_iso_mean": summary["sigma_iso_mean"].tolist(),
            "sigma_iso_sem": [None if not np.isfinite(x) else float(x) for x in summary["sigma_iso_sem"]],
            "sigma_tensor_mean": summary["sigma_tensor_mean"].tolist(),
            "chemical_shifts_ppm": (
                None if summary["chemical_shifts_ppm"] is None
                else [None if not np.isfinite(x) else float(x) for x in summary["chemical_shifts_ppm"]]
            ),
            "sem_curve_max": [
                None if not np.any(np.isfinite(row)) else float(np.nanmax(row))
                for row in summary["convergence"]["sem"]
            ],
            "wall_s_per_snapshot": [float(r["wall_s"]) for r in summary["per_snapshot"]],
        }
        (out_dir / f"nmr_{tag}.json").write_text(json.dumps(json_payload, indent=2) + "\n", encoding="utf-8")

        # CSV summary per solute atom
        csv_path = out_dir / f"nmr_{tag}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["atom_idx", "symbol", "sigma_iso_mean_ppm", "sigma_iso_sem_ppm", "chemical_shift_ppm"])
            shifts = summary["chemical_shifts_ppm"]
            for i, sym in enumerate(summary["solute_symbols"]):
                sh = "" if shifts is None or not np.isfinite(shifts[i]) else f"{shifts[i]:.6f}"
                sem_v = summary["sigma_iso_sem"][i]
                sem_s = "" if not np.isfinite(sem_v) else f"{sem_v:.6f}"
                writer.writerow([i, sym, f"{summary['sigma_iso_mean'][i]:.6f}", sem_s, sh])

    @staticmethod
    def merge_shards(shard_json_paths: Sequence[Union[str, Path]],
                     output_json: Optional[Union[str, Path]] = None,
                     block_size: int = 1) -> Dict[str, Any]:
        """Merge per-workstation shard JSON outputs into a single ensemble average & SEM curve."""
        all_rows: List[Tuple[int, List[float]]] = []
        meta: Dict[str, Any] = {}
        for p in shard_json_paths:
            data = json.loads(Path(p).read_text(encoding="utf-8"))
            if not meta:
                meta = {k: data[k] for k in ("level", "xc", "basis", "spin", "solute_symbols")}
            for fidx, sample in zip(data["frame_indices"], data["sigma_iso_samples"]):
                all_rows.append((int(fidx), sample))
        all_rows.sort(key=lambda t: t[0])
        frame_indices = [r[0] for r in all_rows]
        samples = np.asarray([r[1] for r in all_rows], dtype=np.float64)
        mean_iso, sem_iso = block_average_sem(samples, block_size=block_size)
        curve = convergence_curve(samples, block_size=block_size)
        merged = {
            **meta,
            "n_snapshots": len(frame_indices),
            "frame_indices": frame_indices,
            "sigma_iso_mean": mean_iso.tolist(),
            "sigma_iso_sem": [None if not np.isfinite(x) else float(x) for x in sem_iso],
            "sem_curve_max": [
                None if not np.any(np.isfinite(row)) else float(np.nanmax(row))
                for row in curve["sem"]
            ],
        }
        if output_json is not None:
            Path(output_json).write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
        return merged


# =============================================================================
# Non-Electrostatic Q-E Pair Potential (Universal LJ/Pauli + Optional D3(BJ))
# =============================================================================

def eval_lj_non_electrostatic(
    qm_species: Sequence[str],
    qm_pos_ang: np.ndarray,
    env_species: Sequence[str],
    env_pos_ang: np.ndarray,
    *,
    lj_params: Optional[Dict[str, Tuple[float, float]]] = None,
    repulsive_only: bool = False,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Universal Lorentz-Berthelot UFF Lennard-Jones 12-6 (or repulsive-only r^-12 Pauli) pair term.

    Returns ``(energy_ev, forces_qm_ev_ang, forces_env_ev_ang)`` with exact Newton's 3rd law
    (``sum(f_qm) + sum(f_env) == 0``).
    """
    nq = len(qm_species)
    ne = len(env_species)
    fq = np.zeros((nq, 3), dtype=np.float64)
    fe = np.zeros((ne, 3), dtype=np.float64)
    if nq == 0 or ne == 0:
        return 0.0, fq, fe

    table = lj_params or _UFF_LJ
    sig_q = np.asarray([table.get(s, (3.2, 0.003))[0] for s in qm_species], dtype=np.float64)
    eps_q = np.asarray([table.get(s, (3.2, 0.003))[1] for s in qm_species], dtype=np.float64)
    sig_e = np.asarray([table.get(s, (3.2, 0.003))[0] for s in env_species], dtype=np.float64)
    eps_e = np.asarray([table.get(s, (3.2, 0.003))[1] for s in env_species], dtype=np.float64)

    # Lorentz-Berthelot combining rules
    sig_ij = 0.5 * (sig_q[:, None] + sig_e[None, :])
    eps_ij = np.sqrt(eps_q[:, None] * eps_e[None, :])

    # r_ij = r_i(Q) - r_j(E)
    diff = qm_pos_ang[:, None, :] - env_pos_ang[None, :, :]  # (nq, ne, 3)
    r2 = np.sum(diff ** 2, axis=2)
    r2_safe = np.maximum(r2, 1e-12)
    sr2 = (sig_ij ** 2) / r2_safe
    sr6 = sr2 ** 3
    sr12 = sr6 ** 2

    if repulsive_only:
        e_mat = 4.0 * eps_ij * sr12
        # -dU/dr / r = 48 * eps * sr12 / r^2
        fac = 48.0 * eps_ij * sr12 / r2_safe
    else:
        e_mat = 4.0 * eps_ij * (sr12 - sr6)
        # -dU/dr / r = 24 * eps * (2*sr12 - sr6) / r^2
        fac = 24.0 * eps_ij * (2.0 * sr12 - sr6) / r2_safe

    f_pair = fac[:, :, None] * diff  # force on Q atom i due to E atom j
    fq = np.sum(f_pair, axis=1)
    fe = -np.sum(f_pair, axis=0)
    return float(np.sum(e_mat)), fq, fe


def _eval_d3_cross_term(
    qm_species: Sequence[str],
    qm_pos_ang: np.ndarray,
    env_species: Sequence[str],
    env_pos_ang: np.ndarray,
    xc: str = "pbe",
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Optional cross-region DFT-D3(BJ) dispersion: E_D3(Q+E) - E_D3(Q) - E_D3(E) (via dftd3)."""
    from ase.data import atomic_numbers
    from dftd3.interface import DispersionModel, RationalDampingParam

    method = "pbe0" if xc.lower().startswith("pbe0") else "pbe"
    param = RationalDampingParam(method=method)

    def _run_d3(syms: Sequence[str], pos_a: np.ndarray):
        nums = np.asarray([atomic_numbers[s] for s in syms], dtype=np.int32)
        model = DispersionModel(nums, pos_a * ANG_TO_BOHR)
        res = model.get_dispersion(param, grad=True)
        e_ev = float(res["energy"]) * HA_TO_EV
        f_ev_a = -np.asarray(res["gradient"], dtype=np.float64) * HA_BOHR_TO_EV_ANG
        return e_ev, f_ev_a

    nq = len(qm_species)
    all_syms = list(qm_species) + list(env_species)
    all_pos = np.vstack([qm_pos_ang, env_pos_ang])
    e_all, f_all = _run_d3(all_syms, all_pos)
    e_q, f_q = _run_d3(qm_species, qm_pos_ang)
    e_e, f_e = _run_d3(env_species, env_pos_ang)
    return e_all - e_q - e_e, f_all[:nq] - f_q, f_all[nq:] - f_e


# =============================================================================
# Mode B: CoupledQMMLMD (Additive QM/MACE & Mechanical Subtractive ONIOM)
# =============================================================================

@dataclass
class CoupledMDConfig:
    """Configuration for Mode B live coupled QM/ML-MD."""

    scheme: str = "additive"           # "additive" | "oniom"
    integrator: str = "nve"            # "nve" (Velocity-Verlet) | "baoab" (Langevin NVT)
    dt_fs: float = 0.5
    temperature_K: float = 300.0
    friction_per_fs: float = 0.01      # gamma for BAOAB Langevin NVT
    seed: int = 1
    # QM electronic structure
    xc: str = "pbe"
    basis: str = "def2-svp"
    auxbasis: str = "def2-universal-jkfit"
    grid_level: int = 3
    conv_tol: float = 1e-10
    conv_tol_grad: float = 1e-7
    charge: int = 0
    spin: int = 0                      # 0 => NativeRKS, >0 => NativeUKS
    # Embedding / polarization for additive scheme
    polarizer_mode: str = "variational"  # "variational" (exact g_ext adjoint) | "physical" (ablation) | "static" | "thole"
    use_lj: bool = True
    lj_repulsive_only: bool = False
    use_d3: bool = False
    smearing_sigma_ang: float = POLAR_SIGMA_D_ANG
    thole_a: float = 2.1304
    vacuum_padding_ang: float = 16.0
    scf_options: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CoupledMDResult:
    """Trajectory summary and energy-conservation diagnostics for Mode B QM/ML-MD."""

    steps: int
    dt_fs: float
    times_fs: np.ndarray
    e_pot_ev: np.ndarray
    e_kin_ev: np.ndarray
    e_tot_ev: np.ndarray
    temperature_K: np.ndarray
    drift_mev_per_atom_per_ps: float
    max_abs_drift_mev_per_atom: float
    final_positions_ang: np.ndarray
    final_velocities_ang_per_fs: np.ndarray
    wall_s: float


class CoupledQMMLMD:
    """Mode B live coupled QM/ML-MD engine (Velocity-Verlet NVE and BAOAB Langevin NVT).

    Supports two double-counting-free energy partitioning schemes:
      1. **Additive QM/MACE** (``scheme="additive"``):
         ``E = E_QM(Q; V_E) + E_ML(E) + E_non_elec(Q, E)``
         When ``polarizer_mode="variational"`` with ``MACE-POLAR-1-M/-L``, ``PolarMacePolarizer``
         feeds the exact feature adjoint ``(dphi, dgrad_phi)`` into the QM Fock matrix and returns
         complete ``E_ML(E; phi_QM)`` as ``e_pol`` (so ``E_ML(E)`` and ``F_ext`` are NEVER
         double-counted!).
      2. **Mechanical Subtractive ONIOM** (``scheme="oniom"``):
         ``E = E_QM_vac(Q) + E_ML(Q + E) - E_ML(Q)``
         Uses two dedicated ``ForceField`` instances (``ff_env`` for ``Q+E``, ``ff_qm`` for
         isolated ``Q`` in a padded vacuum box) so neither engine thrashes its neighbor list.

    Supports both closed-shell (``NativeRKS``) and open-shell (``NativeUKS``).
    """

    def __init__(
        self,
        species: Sequence[str],
        positions_ang: np.ndarray,
        qm_indices: Sequence[int],
        *,
        config: Optional[CoupledMDConfig] = None,
        ff_env: Any = None,
        ff_qm: Any = None,
        cell_ang: Optional[np.ndarray] = None,
        velocities_ang_per_fs: Optional[np.ndarray] = None,
        masses_amu: Optional[Sequence[float]] = None,
        mol_ids: Optional[Sequence[int]] = None,
        classical_charge_map: Optional[Dict[str, float]] = None,
        classical_alpha_map: Optional[Dict[str, float]] = None,
    ):
        self.config = config or CoupledMDConfig()
        if self.config.scheme not in ("additive", "oniom"):
            raise ValueError(f"scheme must be 'additive' or 'oniom', got {self.config.scheme!r}")
        if self.config.integrator not in ("nve", "baoab"):
            raise ValueError(f"integrator must be 'nve' or 'baoab', got {self.config.integrator!r}")

        self.species = [str(s) for s in species]
        self.positions = np.asarray(positions_ang, dtype=np.float64).copy()
        n = len(self.species)
        if self.positions.shape != (n, 3):
            raise ValueError(f"positions shape {self.positions.shape} does not match {n} atoms")

        self.qm_idx = np.asarray(qm_indices, dtype=np.int64)
        qm_mask = np.zeros(n, dtype=bool)
        qm_mask[self.qm_idx] = True
        self.env_idx = np.flatnonzero(~qm_mask)
        self.qm_species = [self.species[i] for i in self.qm_idx]
        self.env_species = [self.species[i] for i in self.env_idx]

        self.masses = _masses_for(self.species, masses_amu)
        self.cell_ang = None if cell_ang is None else np.asarray(cell_ang, dtype=np.float64).copy()
        self.ff_env = ff_env
        self.ff_qm = ff_qm
        self._charge_map = classical_charge_map
        self._alpha_map = classical_alpha_map
        self._env_mol_ids = (
            None if mol_ids is None
            else np.asarray(mol_ids, dtype=np.int32)[self.env_idx]
        )

        # Velocities stored internally in Angstrom / fs
        if velocities_ang_per_fs is not None:
            self.velocities = np.asarray(velocities_ang_per_fs, dtype=np.float64).copy()
        else:
            self.velocities = self._draw_maxwell_boltzmann(self.config.temperature_K, self.config.seed)

        self._prev_mf = None
        self._polarizer: Optional[PolarMacePolarizer] = None
        self._rng = np.random.default_rng(self.config.seed)

    def _draw_maxwell_boltzmann(self, temp_k: float, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if temp_k <= 0.0:
            return np.zeros((len(self.species), 3), dtype=np.float64)
        # sigma_v in internal ASE units = sqrt(kB * T / m); convert to A/fs via * FS_TO_ASE_TIME
        sigma_ase = np.sqrt(KB_EV_K * temp_k / self.masses)
        v_ase = rng.normal(0.0, 1.0, size=(len(self.species), 3)) * sigma_ase[:, None]
        # Remove net linear momentum
        p_tot = np.sum(self.masses[:, None] * v_ase, axis=0)
        v_ase -= p_tot[None, :] / np.sum(self.masses)
        return v_ase * FS_TO_ASE_TIME

    def kinetic_energy_ev(self) -> float:
        v_ase = self.velocities * ASE_TIME_TO_FS
        return 0.5 * float(np.sum(self.masses[:, None] * (v_ase ** 2)))

    def temperature_k(self) -> float:
        dof = max(1, 3 * len(self.species) - 3)
        return 2.0 * self.kinetic_energy_ev() / (dof * KB_EV_K)

    def _eval_qm_scf_and_grad(
        self,
        qm_pos_ang: np.ndarray,
        embedding: Any = None,
        return_mm: bool = False,
    ):
        from .gto_grad import nuc_grad
        from .gto_scf import NativeRKS, NativeUKS

        cfg = self.config
        mol = _build_pyscf_mol(self.qm_species, qm_pos_ang, basis=cfg.basis, charge=cfg.charge, spin=cfg.spin)
        opts = dict(
            xc=cfg.xc,
            auxbasis=cfg.auxbasis,
            grid_level=cfg.grid_level,
            conv_tol=cfg.conv_tol,
            conv_tol_grad=cfg.conv_tol_grad,
            embedding=embedding,
        )
        opts.update(cfg.scf_options)
        mf = NativeUKS(mol, **opts) if cfg.spin != 0 else NativeRKS(mol, **opts)
        dm0 = reorthonormalize_dm0(self._prev_mf, mol)
        try:
            e_ha = float(mf.kernel(dm0=dm0))
            if not mf.converged:
                raise RuntimeError(f"Mode B SCF did not converge in {getattr(mf, 'cycles', '?')} cycles")
            grad_out = nuc_grad(mf, return_mm=return_mm)
        finally:
            mf.close()
        self._prev_mf = mf
        return e_ha, grad_out, mf

    def evaluate_energy_and_forces(self, positions_ang: Optional[np.ndarray] = None) -> Tuple[float, np.ndarray]:
        """Compute total potential energy (eV) and conservative forces (eV/Angstrom) on all atoms."""
        pos = self.positions if positions_ang is None else np.asarray(positions_ang, dtype=np.float64)
        n = len(self.species)
        forces = np.zeros((n, 3), dtype=np.float64)
        qm_pos = pos[self.qm_idx]
        env_pos = pos[self.env_idx]
        cfg = self.config

        if cfg.scheme == "oniom":
            # Mechanical Subtractive ONIOM: E = E_QM_vac(Q) + E_ML(Q+E) - E_ML(Q)
            if self.ff_env is None or self.ff_qm is None:
                raise ValueError("scheme='oniom' requires both ff_env (for Q+E) and ff_qm (for Q)")
            e_qm_ha, g_qm_au, _ = self._eval_qm_scf_and_grad(qm_pos, embedding=None, return_mm=False)
            e_tot_ev = e_qm_ha * HA_TO_EV
            forces[self.qm_idx] -= np.asarray(g_qm_au, dtype=np.float64) * HA_BOHR_TO_EV_ANG

            all_atoms = _make_padded_periodic_atoms(
                self.species, pos, cell_ang=self.cell_ang, padding_ang=cfg.vacuum_padding_ang
            )
            e_ml_all, f_ml_all, _ = self.ff_env.evaluate(all_atoms)

            qm_atoms = _make_padded_periodic_atoms(
                self.qm_species, qm_pos, cell_ang=None, padding_ang=cfg.vacuum_padding_ang
            )
            e_ml_qm, f_ml_qm, _ = self.ff_qm.evaluate(qm_atoms)

            e_tot_ev += float(e_ml_all) - float(e_ml_qm)
            forces += np.asarray(f_ml_all, dtype=np.float64)
            forces[self.qm_idx] -= np.asarray(f_ml_qm, dtype=np.float64)
            return e_tot_ev, forces

        # Additive QM/MACE: E = E_QM(Q; V_E) + E_ML(E) + E_non_elec(Q, E)
        if len(self.env_idx) == 0:
            e_qm_ha, g_qm_au, _ = self._eval_qm_scf_and_grad(qm_pos, embedding=None, return_mm=False)
            forces[self.qm_idx] = -np.asarray(g_qm_au, dtype=np.float64) * HA_BOHR_TO_EV_ANG
            return e_qm_ha * HA_TO_EV, forces

        from .solvation import Embedding

        e_tot_ev = 0.0
        emb = None
        pmode = cfg.polarizer_mode.strip().lower()

        if pmode in ("variational", "physical"):
            if self.ff_env is None:
                raise ValueError(f"polarizer_mode={pmode!r} requires a MACE-POLAR-1 ForceField in ff_env")
            if self._polarizer is None:
                self._polarizer = PolarMacePolarizer(
                    self.ff_env,
                    solvent_species=self.env_species,
                    solvent_positions_ang=env_pos,
                    solvent_cell_ang=self.cell_ang,
                    mode=pmode,
                    compute_forces=True,
                    vacuum_padding_ang=cfg.vacuum_padding_ang,
                )
            else:
                self._polarizer.update_solvent_positions(env_pos, cell_ang=self.cell_ang)

            emb = Embedding(
                coords=env_pos * ANG_TO_BOHR,
                charges=np.zeros(len(self.env_idx), dtype=np.float64),
                polarizer=self._polarizer,
                smearing_sigma=POLAR_SIGMA_D_BOHR,
            )
            try:
                e_qm_ha, grad_pair, _ = self._eval_qm_scf_and_grad(qm_pos, embedding=emb, return_mm=True)
                g_qm_au, _ = grad_pair
                if pmode == "variational":
                    # The SCF already includes E_ML(E; phi_QM).
                    e_tot_ev += e_qm_ha * HA_TO_EV
                else:
                    # Physical ablation: replace the fixed-multipole direct energy with
                    # the ML energy. Its solvent force is not Embedding.grad's partial derivative.
                    e_ml_ha = self._polarizer.last_energy_ha
                    e_dir_ha = self._polarizer.last_e_direct_ha
                    assert e_ml_ha is not None and e_dir_ha is not None
                    e_tot_ev += (e_qm_ha + (e_ml_ha - e_dir_ha)) * HA_TO_EV
                forces[self.qm_idx] -= np.asarray(g_qm_au, dtype=np.float64) * HA_BOHR_TO_EV_ANG
                forces[self.env_idx] += self._polarizer.last_mm_forces_au() * HA_BOHR_TO_EV_ANG
            finally:
                if hasattr(emb, "close"):
                    emb.close()
        elif pmode in ("static", "thole"):
            q_e, alpha_bohr3 = _classical_charges_and_alphas(
                self.env_species, self._charge_map, self._alpha_map
            )
            emb = Embedding(
                coords=env_pos * ANG_TO_BOHR,
                charges=q_e,
                polarizabilities=alpha_bohr3 if pmode == "thole" else None,
                thole_a=cfg.thole_a,
                mol_ids=self._env_mol_ids,
                smearing_sigma=None if pmode == "thole" else cfg.smearing_sigma_ang * ANG_TO_BOHR,
            )
            try:
                e_qm_ha, (g_qm_au, g_mm_au), _ = self._eval_qm_scf_and_grad(qm_pos, embedding=emb, return_mm=True)
                e_tot_ev += e_qm_ha * HA_TO_EV
                forces[self.qm_idx] -= np.asarray(g_qm_au, dtype=np.float64) * HA_BOHR_TO_EV_ANG
                if g_mm_au is not None:
                    forces[self.env_idx] -= np.asarray(g_mm_au, dtype=np.float64) * HA_BOHR_TO_EV_ANG
            finally:
                if hasattr(emb, "close"):
                    emb.close()
            if self.ff_env is not None:
                env_atoms = _make_padded_periodic_atoms(
                    self.env_species, env_pos, cell_ang=self.cell_ang, padding_ang=cfg.vacuum_padding_ang
                )
                e_env, f_env, _ = self.ff_env.evaluate(env_atoms)
                e_tot_ev += float(e_env)
                forces[self.env_idx] += np.asarray(f_env, dtype=np.float64)
        else:
            raise ValueError(f"Unknown polarizer_mode {cfg.polarizer_mode!r}")

        # Non-electrostatic Q-E interaction (universal LJ/Pauli + optional cross-region D3(BJ))
        if cfg.use_lj:
            e_lj, f_lj_q, f_lj_e = eval_lj_non_electrostatic(
                self.qm_species, qm_pos, self.env_species, env_pos,
                repulsive_only=cfg.lj_repulsive_only,
            )
            e_tot_ev += e_lj
            forces[self.qm_idx] += f_lj_q
            forces[self.env_idx] += f_lj_e

        if cfg.use_d3:
            e_d3, f_d3_q, f_d3_e = _eval_d3_cross_term(
                self.qm_species, qm_pos, self.env_species, env_pos, xc=cfg.xc
            )
            e_tot_ev += e_d3
            forces[self.qm_idx] += f_d3_q
            forces[self.env_idx] += f_d3_e

        return e_tot_ev, forces

    def run(
        self,
        steps: int,
        *,
        on_step: Optional[Callable[[Dict[str, float], np.ndarray, np.ndarray, np.ndarray], None]] = None,
    ) -> CoupledMDResult:
        """Run ``steps`` of Velocity-Verlet NVE or BAOAB Langevin NVT coupled QM/ML-MD."""
        t0 = time.perf_counter()
        cfg = self.config
        dt_fs = float(cfg.dt_fs)
        dt_ase = dt_fs * FS_TO_ASE_TIME
        inv_m = 1.0 / self.masses[:, None]
        n_atoms = len(self.species)

        # Convert velocities to internal ASE units (A / t_ase) for exact symplectic arithmetic
        v = self.velocities * ASE_TIME_TO_FS
        e_pot, forces = self.evaluate_energy_and_forces(self.positions)

        times = np.empty(steps + 1, dtype=np.float64)
        ep_log = np.empty(steps + 1, dtype=np.float64)
        ek_log = np.empty(steps + 1, dtype=np.float64)
        et_log = np.empty(steps + 1, dtype=np.float64)
        temp_log = np.empty(steps + 1, dtype=np.float64)

        def _record(step_idx: int, ep: float, vel_ase: np.ndarray, frc: np.ndarray) -> None:
            ek = 0.5 * float(np.sum(self.masses[:, None] * (vel_ase ** 2)))
            dof = max(1, 3 * n_atoms - 3)
            tk = 2.0 * ek / (dof * KB_EV_K)
            times[step_idx] = step_idx * dt_fs
            ep_log[step_idx] = ep
            ek_log[step_idx] = ek
            et_log[step_idx] = ep + ek
            temp_log[step_idx] = tk
            if on_step is not None:
                on_step(
                    {
                        "step": float(step_idx),
                        "time_fs": times[step_idx],
                        "e_pot_ev": ep,
                        "e_kin_ev": ek,
                        "e_tot_ev": ep + ek,
                        "temperature_K": tk,
                    },
                    self.positions.copy(),
                    (vel_ase * FS_TO_ASE_TIME).copy(),
                    frc.copy(),
                )

        _record(0, e_pot, v, forces)

        if cfg.integrator == "nve":
            for s in range(1, steps + 1):
                # Velocity-Verlet: B -> A -> force -> B
                v += 0.5 * dt_ase * (forces * inv_m)
                self.positions += dt_ase * v
                e_pot, forces = self.evaluate_energy_and_forces(self.positions)
                v += 0.5 * dt_ase * (forces * inv_m)
                _record(s, e_pot, v, forces)
        else:
            # BAOAB Langevin (Leimkuhler & Matthews 2013)
            gamma_ase = float(cfg.friction_per_fs) * ASE_TIME_TO_FS
            c1 = math.exp(-gamma_ase * dt_ase)
            c2 = math.sqrt(max(0.0, 1.0 - c1 * c1))
            sigma_th = np.sqrt(KB_EV_K * float(cfg.temperature_K) * inv_m)
            for s in range(1, steps + 1):
                # B: half velocity kick
                v += 0.5 * dt_ase * (forces * inv_m)
                # A: half position drift
                self.positions += 0.5 * dt_ase * v
                # O: exact Ornstein-Uhlenbeck step
                v = c1 * v + c2 * sigma_th * self._rng.standard_normal(v.shape)
                # A: half position drift
                self.positions += 0.5 * dt_ase * v
                # Re-evaluate forces
                e_pot, forces = self.evaluate_energy_and_forces(self.positions)
                # B: half velocity kick
                v += 0.5 * dt_ase * (forces * inv_m)
                _record(s, e_pot, v, forces)

        self.velocities = v * FS_TO_ASE_TIME

        # Compute NVE energy drift slope (meV / atom / ps) via linear regression
        if steps >= 1 and times[-1] > 0.0:
            t_ps = times * 1.0e-3
            de_mev_at = (et_log - et_log[0]) * 1000.0 / float(n_atoms)
            slope = float(np.polyfit(t_ps, de_mev_at, 1)[0])
            max_abs = float(np.max(np.abs(de_mev_at)))
        else:
            slope = 0.0
            max_abs = 0.0

        return CoupledMDResult(
            steps=steps,
            dt_fs=dt_fs,
            times_fs=times,
            e_pot_ev=ep_log,
            e_kin_ev=ek_log,
            e_tot_ev=et_log,
            temperature_K=temp_log,
            drift_mev_per_atom_per_ps=slope,
            max_abs_drift_mev_per_atom=max_abs,
            final_positions_ang=self.positions.copy(),
            final_velocities_ang_per_fs=self.velocities.copy(),
            wall_s=time.perf_counter() - t0,
        )

    def close(self) -> None:
        if self._polarizer is not None:
            self._polarizer.close()
            self._polarizer = None


__all__ = [
    "BOHR_TO_ANG",
    "ANG_TO_BOHR",
    "HA_TO_EV",
    "EV_TO_HA",
    "HA_BOHR_TO_EV_ANG",
    "EV_ANG_TO_HA_BOHR",
    "POLAR_SIGMA_D_ANG",
    "POLAR_SIGMA_F_ANG",
    "POLAR_SIGMA_D_BOHR",
    "POLAR_SIGMA_F_BOHR",
    "CarvedDroplet",
    "KabschResult",
    "unwrap_and_carve_droplet",
    "kabsch_align",
    "rotate_shielding_tensors",
    "reorthonormalize_dm0",
    "bms_external_correction_ppm",
    "internal_chemical_shift",
    "block_average_sem",
    "convergence_curve",
    "PolarMacePolarizer",
    "SnapshotNMRConfig",
    "SnapshotNMRPipeline",
    "eval_lj_non_electrostatic",
    "CoupledMDConfig",
    "CoupledMDResult",
    "CoupledQMMLMD",
]
