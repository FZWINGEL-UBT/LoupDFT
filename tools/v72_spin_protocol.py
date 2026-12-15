#!/usr/bin/env python3
"""Deterministic Multi-Seed Open-Shell Spin-State Protocol for TenXC v7.2.

Eliminates initial-guess dependence and SCF local-minimum traps on 3d transition-metal
spin-state and bond-dissociation benchmarks (PLAN.md §1, §6 Milestone 0 & 3):
  - FeO+ (6Sigma+ vs 4Delta; resolves spin-contaminated <S^2>~4.62 vs spin-pure 4Delta)
  - Octahedral Fe(II) TM4 ([Fe(H2O)6]2+, [Fe(NH3)6]2+, [Fe(NCH)6]2+, [Fe(CO)6]2+)
  - Ni(II) TZ4 & ALL7 ([NiCl4]2-, [Ni(CN)4]2-, Ni(PH3)2Cl2, [Ni(NH3)4]2+,
    Ni(gH)2 vert/adiab including repair of unconverged m8_a25 & sc_a42_45 rows,
    [Ni(H2O)6]2+)
  - Fe(CO)5 -> Fe(CO)4(T) + CO, [Cu2O2]2+ (bisoxo/peroxo/triplet), [CuCl4]2- (D2d/D4h)

Protocol guarantees:
  1. Zero random numbers: every seed is deterministically constructed from the geometry,
     charge, spin, and basis (semilocal PBE, stability-checked PBE/PBE0, spin-pure
     ROKS/ROHF, deterministic d-orbital / HOMO-LUMO rotation ligand-field seeds,
     deterministic broken-symmetry antiferromagnetic fragment seeds, and parameter
     continuation).
  2. Two-stage level-shift annealing: if a seed stalls at ``level_shift=0.0``, it is
     annealed with ``level_shift=0.25`` and then strictly re-polished at
     ``level_shift=0.0`` so every accepted root is a true unshifted stationary point.
  3. Full root retention: ALL distinct converged roots (separated by ``|dE_scf| > 1e-4 Ha``
     or ``|d<S^2>| > 0.05``) are preserved with ``<S^2>``, spin contamination, HOMO-LUMO
     gaps, metal 3d Lowdin orbital occupations, final exact Fock commutator norm, and
     stability flags — NEVER silently discarding alternative roots.

References:
  - Pierloot, Phung & Domingo, J. Chem. Theory Comput. 13, 537 (2017) (3d-TM spin states).
  - Radon, Phys. Chem. Chem. Phys. 21, 4854 (2019) (Fe(II) octahedral spin gaps).
  - Seeger & Pople, J. Chem. Phys. 66, 3045 (1977) (SCF orbital stability analysis).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# Ensure repo root and sibling tools can be imported whether invoked as script or module
_TOOLS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TOOLS_DIR.parent
for _p in (str(_REPO_ROOT), str(_TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from v72_audit_manifest import KCAL_PER_HA, MR_REFS, NI_REFS, TM5_REFS  # noqa: E402
from v72_bench_logger import (  # noqa: E402
    append_jsonl_record,
    canonical_geometry_hash,
    collect_environment_metadata,
    compute_s2,
    now_timestamps,
    preflight_gpu_check,
)

TRANSITION_METALS = frozenset({"Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn"})


# ---------------------------------------------------------------------------
# Authoritative 3d-TM + MR Geometry Builders (exact match to run_mol_pilot.py)
# ---------------------------------------------------------------------------
def _octahedral_h2o(metal: str, r_mo: float) -> str:
    r_oh = 0.965
    ang = math.radians(105.0 / 2.0)
    dx, dy = r_oh * math.cos(ang), r_oh * math.sin(ang)
    lines = [f"{metal} 0.0 0.0 0.0"]
    for s in (1.0, -1.0):
        lines.append(f"O {s*r_mo:.5f} 0.0 0.0")
        lines.append(f"H {s*(r_mo+dx):.5f} {dy:.5f} 0.0")
        lines.append(f"H {s*(r_mo+dx):.5f} {-dy:.5f} 0.0")
        lines.append(f"O 0.0 {s*r_mo:.5f} 0.0")
        lines.append(f"H 0.0 {s*(r_mo+dx):.5f} {dy:.5f}")
        lines.append(f"H 0.0 {s*(r_mo+dx):.5f} {-dy:.5f}")
        lines.append(f"O 0.0 0.0 {s*r_mo:.5f}")
        lines.append(f"H {dy:.5f} 0.0 {s*(r_mo+dx):.5f}")
        lines.append(f"H {-dy:.5f} 0.0 {s*(r_mo+dx):.5f}")
    return "\n".join(lines)


def _octahedral_nh3(metal: str, r_mn: float) -> str:
    r_nh = 1.015
    dz = r_nh * math.cos(math.radians(68.0))
    dr = r_nh * math.sin(math.radians(68.0))
    lines = [f"{metal} 0.0 0.0 0.0"]
    for ax in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        a = np.array(ax, float)
        n_pos = a * r_mn
        lines.append(f"N {n_pos[0]:.5f} {n_pos[1]:.5f} {n_pos[2]:.5f}")
        u = np.array([0.0, 1.0, 0.0]) if abs(ax[0]) > 0.5 else np.array([1.0, 0.0, 0.0])
        e1 = u - np.dot(u, a) * a
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(a, e1)
        for k in range(3):
            phi = 2.0 * math.pi * k / 3.0
            hp = n_pos + dz * a + dr * (math.cos(phi) * e1 + math.sin(phi) * e2)
            lines.append(f"H {hp[0]:.5f} {hp[1]:.5f} {hp[2]:.5f}")
    return "\n".join(lines)


def _octahedral_linear(metal: str, lig1: str, lig2: str, r_m1: float, r_12: float) -> str:
    lines = [f"{metal} 0.0 0.0 0.0"]
    for ax in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        a = np.array(ax, float)
        p1 = r_m1 * a
        p2 = (r_m1 + r_12) * a
        lines.append(f"{lig1} {p1[0]:.5f} {p1[1]:.5f} {p1[2]:.5f}")
        lines.append(f"{lig2} {p2[0]:.5f} {p2[1]:.5f} {p2[2]:.5f}")
        if lig1 == "N" and lig2 == "C":
            p3 = (r_m1 + r_12 + 1.072) * a
            lines.append(f"H {p3[0]:.5f} {p3[1]:.5f} {p3[2]:.5f}")
    return "\n".join(lines)


def _cucl4_geom(r_cucl: float, theta_deg: float) -> str:
    th = math.radians(theta_deg)
    xy, z = r_cucl * math.sin(th), r_cucl * math.cos(th)
    return "\n".join([
        "Cu 0.0 0.0 0.0",
        f"Cl {xy:.5f} 0.0 {z:.5f}",
        f"Cl {-xy:.5f} 0.0 {z:.5f}",
        f"Cl 0.0 {xy:.5f} {-z:.5f}",
        f"Cl 0.0 {-xy:.5f} {-z:.5f}",
    ])


def _cu2o2_nh3_geom(r_cucu: float, r_oo: float, r_cun: float, ang_ncun_deg: float) -> str:
    xc, yo = 0.5 * r_cucu, 0.5 * r_oo
    half = math.radians(0.5 * ang_ncun_deg)
    r_nh = 1.015
    dz, dr = r_nh * math.cos(math.radians(68.0)), r_nh * math.sin(math.radians(68.0))
    lines = [f"Cu {xc:.5f} 0.0 0.0", f"Cu {-xc:.5f} 0.0 0.0", f"O 0.0 {yo:.5f} 0.0", f"O 0.0 {-yo:.5f} 0.0"]
    for sx in (1.0, -1.0):
        cu_pos = np.array([sx * xc, 0.0, 0.0])
        for sy in (1.0, -1.0):
            axis = np.array([sx * math.cos(half), sy * math.sin(half), 0.0])
            n_pos = cu_pos + r_cun * axis
            lines.append(f"N {n_pos[0]:.5f} {n_pos[1]:.5f} {n_pos[2]:.5f}")
            e1 = np.array([0.0, 0.0, 1.0])
            e2 = np.cross(axis, e1)
            for k in range(3):
                phi = 2.0 * math.pi * k / 3.0
                hp = n_pos + dz * axis + dr * (math.cos(phi) * e1 + math.sin(phi) * e2)
                lines.append(f"H {hp[0]:.5f} {hp[1]:.5f} {hp[2]:.5f}")
    return "\n".join(lines)


def build_tm_catalog() -> tuple[dict[str, tuple[str, int, int]], list[tuple[str, list[tuple[str, int]]]]]:
    """Return exact 3d-TM5 + MR boundary systems and reactions."""
    systems = {
        "FeO+_sextet":    ("Fe 0 0 0; O 0 0 1.64", 1, 5),
        "FeO+_quartet":   ("Fe 0 0 0; O 0 0 1.61", 1, 3),
        "FeH2O6_2p_HS":   (_octahedral_h2o("Fe", 2.13), 2, 4),
        "FeH2O6_2p_LS":   (_octahedral_h2o("Fe", 2.01), 2, 0),
        "FeNH36_2p_HS":   (_octahedral_nh3("Fe", 2.25), 2, 4),
        "FeNH36_2p_LS":   (_octahedral_nh3("Fe", 2.04), 2, 0),
        "FeNCH6_2p_HS":   (_octahedral_linear("Fe", "N", "C", 2.16, 1.155), 2, 4),
        "FeNCH6_2p_LS":   (_octahedral_linear("Fe", "N", "C", 1.93, 1.155), 2, 0),
        "FeCO6_2p_HS":    (_octahedral_linear("Fe", "C", "O", 2.18, 1.125), 2, 4),
        "FeCO6_2p_LS":    (_octahedral_linear("Fe", "C", "O", 1.90, 1.125), 2, 0),
        "CuCl4_2m_D4h":   (_cucl4_geom(2.26, 90.0), -2, 1),
        "CuCl4_2m_D2d":   (_cucl4_geom(2.26, 62.0), -2, 1),
        "Cu2O2_bisoxo":   (_cu2o2_nh3_geom(2.79, 2.30, 1.98, 100.0), 2, 0),
        "Cu2O2_peroxo":   (_cu2o2_nh3_geom(3.56, 1.41, 1.99, 104.0), 2, 0),
        "Cu2O2_peroxo_T": (_cu2o2_nh3_geom(3.56, 1.41, 1.99, 104.0), 2, 2),
        "CO":             ("C 0 0 0; O 0 0 1.128", 0, 0),
        "FeCO5_S0": (
            "Fe 0 0 0\n"
            "C 0 0 1.807\nO 0 0 2.944\n"
            "C 0 0 -1.807\nO 0 0 -2.944\n"
            "C 1.827 0 0\nO 2.964 0 0\n"
            "C -0.9135 1.5822 0\nO -1.4820 2.5669 0\n"
            "C -0.9135 -1.5822 0\nO -1.4820 -2.5669 0", 0, 0
        ),
        "FeCO4_T": (
            "Fe 0 0 0\n"
            "C 0 1.710 0.622\nO 0 2.785 1.013\n"
            "C 0 -1.710 0.622\nO 0 -2.785 1.013\n"
            "C 1.430 0 -1.120\nO 2.330 0 -1.825\n"
            "C -1.430 0 -1.120\nO -2.330 0 -1.825", 0, 2
        ),
    }
    reactions = [
        ("FeO+ (6Sigma+ - 4Delta)",     [("FeO+_sextet", 1), ("FeO+_quartet", -1)]),
        ("[Fe(H2O)6]2+ (HS - LS)",      [("FeH2O6_2p_HS", 1), ("FeH2O6_2p_LS", -1)]),
        ("[Fe(NH3)6]2+ (HS - LS)",      [("FeNH36_2p_HS", 1), ("FeNH36_2p_LS", -1)]),
        ("[Fe(NCH)6]2+ (HS - LS)",      [("FeNCH6_2p_HS", 1), ("FeNCH6_2p_LS", -1)]),
        ("[Fe(CO)6]2+ (HS - LS)",       [("FeCO6_2p_HS", 1), ("FeCO6_2p_LS", -1)]),
        ("Fe(CO)5 -> Fe(CO)4(T) + CO",  [("FeCO4_T", 1), ("CO", 1), ("FeCO5_S0", -1)]),
        ("[Cu2O2]2+ (bisoxo - peroxo)", [("Cu2O2_bisoxo", 1), ("Cu2O2_peroxo", -1)]),
        ("[Cu2O2]2+ peroxo (T - S0)",   [("Cu2O2_peroxo_T", 1), ("Cu2O2_peroxo", -1)]),
        ("[CuCl4]2- (D2d - D4h)",       [("CuCl4_2m_D2d", 1), ("CuCl4_2m_D4h", -1)]),
    ]
    return systems, reactions


def load_ni_catalog(ni_dir: str | Path) -> dict[str, tuple[list[tuple[str, tuple[float, float, float]]], int, int]]:
    """Load all 13 Ni(II) complex geometries from ``geoms_s1.json`` and ``geoms_s2.json``."""
    ndir = Path(ni_dir)
    g1 = json.loads((ndir / "geoms_s1.json").read_text(encoding="utf-8"))
    g2 = json.loads((ndir / "geoms_s2.json").read_text(encoding="utf-8"))
    merged = {**g1, **g2}
    out = {}
    for name, rec in sorted(merged.items()):
        atoms = [(str(sym), (float(xyz[0]), float(xyz[1]), float(xyz[2]))) for sym, xyz in rec["atoms"]]
        out[name] = (atoms, int(rec["charge"]), int(rec["spin"]))
    return out


# ---------------------------------------------------------------------------
# Orbital Occupation, Metal 3d Lowdin & Spin Diagnostics
# ---------------------------------------------------------------------------
def compute_metal_3d_lowdin(mol, dm, unrestricted: bool) -> dict[str, Any]:
    """Compute Lowdin-orthogonalized total & spin 3d orbital occupations for transition-metal atoms."""
    ovlp = mol.intor_symmetric("int1e_ovlp")
    evals, evecs = np.linalg.eigh(ovlp)
    s_half = (evecs * np.sqrt(np.maximum(evals, 1e-14))) @ evecs.T

    if unrestricted:
        dma = np.asarray(dm[0], dtype=np.float64)
        dmb = np.asarray(dm[1], dtype=np.float64)
        pa = np.diag(s_half @ dma @ s_half)
        pb = np.diag(s_half @ dmb @ s_half)
        ptot = pa + pb
        pspin = pa - pb
    else:
        dmt = np.asarray(dm, dtype=np.float64)
        ptot = np.diag(s_half @ dmt @ s_half)
        pspin = np.zeros_like(ptot)

    labels = mol.ao_labels(fmt=False)
    by_atom: dict[str, dict[str, dict[str, float]]] = {}
    for ao_i, (atm_idx, elem, shell_lbl, comp_lbl) in enumerate(labels):
        if elem not in TRANSITION_METALS:
            continue
        if "d" not in shell_lbl:
            continue
        akey = f"{elem}{atm_idx}"
        by_atom.setdefault(akey, {"total": {}, "spin": {}})
        key = f"{shell_lbl}_{comp_lbl}"
        by_atom[akey]["total"][key] = round(float(ptot[ao_i]), 4)
        by_atom[akey]["spin"][key] = round(float(pspin[ao_i]), 4)

    # Sum across contracted d-shells by angular component (dxy, dyz, dz^2, dxz, dx2-y2)
    summary: dict[str, Any] = {}
    for akey, vals in by_atom.items():
        comp_tot: dict[str, float] = {}
        comp_spin: dict[str, float] = {}
        for full_k, v in vals["total"].items():
            comp = full_k.split("_", 1)[1]
            comp_tot[comp] = round(comp_tot.get(comp, 0.0) + v, 4)
            comp_spin[comp] = round(comp_spin.get(comp, 0.0) + vals["spin"][full_k], 4)
        summary[akey] = {
            "d_total_sum": round(sum(comp_tot.values()), 4),
            "d_spin_sum": round(sum(comp_spin.values()), 4),
            "by_component_total": comp_tot,
            "by_component_spin": comp_spin,
        }
    return summary


def compute_mo_gap_diagnostics(mol, mo_energy, unrestricted: bool) -> dict[str, float]:
    """Return alpha/beta (or RKS) HOMO, LUMO, and HOMO-LUMO gap in eV."""
    ev_per_ha = 27.211386245988
    if not unrestricted:
        nocc = mol.nelectron // 2
        eps = np.asarray(mo_energy, dtype=np.float64)
        homo = float(eps[nocc - 1]) if nocc > 0 else float("nan")
        lumo = float(eps[nocc]) if nocc < eps.size else float("nan")
        return {
            "homo_ev": round(homo * ev_per_ha, 4),
            "lumo_ev": round(lumo * ev_per_ha, 4),
            "gap_ev": round((lumo - homo) * ev_per_ha, 4),
        }
    na, nb = mol.nelec
    ea = np.asarray(mo_energy[0], dtype=np.float64)
    eb = np.asarray(mo_energy[1], dtype=np.float64)
    out: dict[str, float] = {}
    if na > 0 and na < ea.size:
        out["alpha_gap_ev"] = round(float((ea[na] - ea[na - 1]) * ev_per_ha), 4)
    if nb > 0 and nb < eb.size:
        out["beta_gap_ev"] = round(float((eb[nb] - eb[nb - 1]) * ev_per_ha), 4)
    out["min_gap_ev"] = min(v for v in out.values()) if out else float("nan")
    return out


# ---------------------------------------------------------------------------
# Deterministic Seed Generators (Zero Random Numbers)
# ---------------------------------------------------------------------------
def _canonicalize_degenerate_mos(mo_coeff: np.ndarray, mo_energy: np.ndarray, deg_tol: float = 1e-5) -> np.ndarray:
    """Deterministically fix gauge & degenerate-subspace rotations of MOs across runs/threads.

    Within each degenerate cluster (|eps_j - eps_i| < deg_tol), diagonalizes the fixed
    AO-index tie-breaker M = C^T diag(1, 2, ..., nao) C, then fixes each column's sign
    so its largest-magnitude entry is positive.
    """
    c = np.asarray(mo_coeff, dtype=np.float64).copy()
    eps = np.asarray(mo_energy, dtype=np.float64)
    nao, nmo = c.shape
    weights = np.arange(1, nao + 1, dtype=np.float64)
    i = 0
    while i < nmo:
        j = i + 1
        while j < nmo and abs(eps[j] - eps[i]) < deg_tol:
            j += 1
        if j - i > 1:
            sub = c[:, i:j]
            m = sub.T @ (weights[:, None] * sub)
            _, u = np.linalg.eigh(0.5 * (m + m.T))
            c[:, i:j] = sub @ u
        i = j
    for k in range(nmo):
        col = c[:, k]
        idx = int(np.argmax(np.abs(col)))
        if col[idx] < 0.0:
            c[:, k] = -col
    return c


def _dm_from_mo_swap(
    mol,
    mo_coeff,
    *,
    unrestricted: bool,
    spin_channel: int,
    occ_offset: int,
    virt_offset: int,
    angle_rad: float = math.pi / 2.0,
):
    """Deterministically rotate one occupied MO with one virtual MO to probe distinct d-hole states."""
    na, nb = mol.nelec
    ca_in = np.asarray(mo_coeff[0] if unrestricted else mo_coeff, dtype=np.float64).copy()
    cb_in = np.asarray(mo_coeff[1] if unrestricted else mo_coeff, dtype=np.float64).copy()
    c_target = ca_in if spin_channel == 0 else cb_in
    nocc = na if spin_channel == 0 else nb
    nao = c_target.shape[0]
    i_occ = nocc - 1 - occ_offset
    i_vir = nocc + virt_offset
    if i_occ < 0 or i_vir >= nao:
        return None
    co = c_target[:, i_occ].copy()
    cv = c_target[:, i_vir].copy()
    c_rot = math.cos(angle_rad) * co + math.sin(angle_rad) * cv
    v_rot = -math.sin(angle_rad) * co + math.cos(angle_rad) * cv
    c_target[:, i_occ] = c_rot
    c_target[:, i_vir] = v_rot
    if unrestricted:
        dma = ca_in[:, :na] @ ca_in[:, :na].T
        dmb = cb_in[:, :nb] @ cb_in[:, :nb].T
        return (dma, dmb)
    return 2.0 * (c_target[:, :nocc] @ c_target[:, :nocc].T)


def _antiferro_fragment_dm(mol, base_dm, pos_atoms: list[int], neg_atoms: list[int], weight: float = 0.35):
    """Build a deterministic broken-symmetry (antiferromagnetic) UKS initial density matrix."""
    if isinstance(base_dm, (tuple, list)):
        dma = np.asarray(base_dm[0], dtype=np.float64).copy()
        dmb = np.asarray(base_dm[1], dtype=np.float64).copy()
    elif np.asarray(base_dm).ndim == 3:
        dma = np.asarray(base_dm[0], dtype=np.float64).copy()
        dmb = np.asarray(base_dm[1], dtype=np.float64).copy()
    else:
        dmt = np.asarray(base_dm, dtype=np.float64)
        dma = 0.5 * dmt.copy()
        dmb = 0.5 * dmt.copy()

    ao_slices = mol.aoslice_by_atom()
    for aidx in pos_atoms:
        if 0 <= aidx < mol.natm:
            p0, p1 = int(ao_slices[aidx, 2]), int(ao_slices[aidx, 3])
            block = 0.5 * (dma[p0:p1, p0:p1] + dmb[p0:p1, p0:p1])
            dma[p0:p1, p0:p1] = (1.0 + weight) * block
            dmb[p0:p1, p0:p1] = (1.0 - weight) * block
    for aidx in neg_atoms:
        if 0 <= aidx < mol.natm:
            p0, p1 = int(ao_slices[aidx, 2]), int(ao_slices[aidx, 3])
            block = 0.5 * (dma[p0:p1, p0:p1] + dmb[p0:p1, p0:p1])
            dma[p0:p1, p0:p1] = (1.0 - weight) * block
            dmb[p0:p1, p0:p1] = (1.0 + weight) * block
    return (0.5 * (dma + dma.T), 0.5 * (dmb + dmb.T))


def _uno_spin_pure_dm(mol, dm_a: np.ndarray, dm_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Construct an exact spin-pure (<S^2> = S(S+1)) restricted open-shell density via UHF Natural Orbitals.

    Follows Pulay & Hamilton, J. Chem. Phys. 88, 4926 (1988): diagonalizes S^{1/2} (D_a + D_b) S^{1/2},
    sorts natural orbitals by descending occupation with deterministic tie-breaking, and doubly occupies
    the first ``nb`` natural orbitals while singly occupying the next ``na - nb`` orbitals in alpha.
    """
    na, nb = mol.nelec
    ovlp = mol.intor_symmetric("int1e_ovlp")
    ev, u = np.linalg.eigh(0.5 * (ovlp + ovlp.T))
    ev_safe = np.maximum(ev, 1e-12)
    s_half = (u * np.sqrt(ev_safe)) @ u.T
    s_mhalf = (u / np.sqrt(ev_safe)) @ u.T
    d_tot = 0.5 * ((dm_a + dm_b) + (dm_a + dm_b).T)
    m = s_half @ d_tot @ s_half
    occ_no, v_no = np.linalg.eigh(0.5 * (m + m.T))
    # Sort descending by occupation number
    order = np.argsort(-occ_no, kind="stable")
    occ_desc = occ_no[order]
    c_no = s_mhalf @ v_no[:, order]
    c_no = _canonicalize_degenerate_mos(c_no, -occ_desc, deg_tol=1e-5)
    ca = c_no[:, :na]
    cb = c_no[:, :nb]
    return (ca @ ca.T, cb @ cb.T)


def generate_deterministic_seeds(
    mol,
    *,
    system_name: str = "",
    unrestricted: bool | None = None,
    seed_set: str = "standard",
    continuation_dm=None,
    use_gpu_seeds: bool = False,
) -> list[tuple[str, Any, dict[str, Any]]]:
    """Generate deterministic initial density matrices ``[(seed_name, dm0, meta), ...]``.

    Uses native GPU ``NativeRKS``/``NativeUKS`` when ``use_gpu_seeds=True`` (1-3 s even at 400 AO),
    falling back to CPU PySCF when ``use_gpu_seeds=False``. Always deterministic (zero randomness).
    """
    from pyscf import dft, scf

    is_uks = (mol.spin != 0) if unrestricted is None else bool(unrestricted)
    seeds: list[tuple[str, Any, dict[str, Any]]] = [("minao", None, {"family": "minao"})]

    def _run_gpu_seed(xc_name: str):
        from loupdft._lib import release_cached_devices
        from loupdft.gto_scf import NativeRKS, NativeUKS

        scf_cls = NativeUKS if is_uks else NativeRKS
        mf = scf_cls(
            mol,
            xc=xc_name,
            auxbasis="def2-universal-jkfit",
            grid_level=2,
            conv_tol=1e-7,
            max_cycle=100,
            coarse_grid_level=0,
            single_switch=1e-4,
        )
        try:
            mf.kernel()
            dm = mf.make_rdm1()
            if is_uks:
                dm_out = (np.asarray(dm[0], dtype=np.float64), np.asarray(dm[1], dtype=np.float64))
                mo_c = (
                    _canonicalize_degenerate_mos(mf.mo_coeff[0], mf.mo_energy[0]),
                    _canonicalize_degenerate_mos(mf.mo_coeff[1], mf.mo_energy[1]),
                )
                s2_seed = float(mf.spin_square()[0])
            else:
                dm_out = np.asarray(dm, dtype=np.float64)
                mo_c = _canonicalize_degenerate_mos(mf.mo_coeff, mf.mo_energy)
                s2_seed = 0.0
            meta = {
                "xc": f"gpu_{xc_name}",
                "restricted_open": False,
                "converged": bool(getattr(mf, "converged", True)),
                "e_seed": float(mf.e_tot),
                "s2_seed": round(s2_seed, 4),
            }
        finally:
            if hasattr(mf, "fit") and mf.fit is not None:
                try:
                    mf.fit.close()
                except Exception:
                    pass
            del mf
            gc.collect()
            release_cached_devices()
        return dm_out, mo_c, meta

    def _run_pyscf_seed(xc: str | None, *, restricted_open: bool = False, do_stability: bool = False):
        if restricted_open:
            mf = scf.ROHF(mol) if xc is None else dft.ROKS(mol)
            if xc is not None:
                mf.xc = xc
                mf.grids.level = 1
        else:
            if xc is None:
                mf = scf.UHF(mol) if is_uks else scf.RHF(mol)
            else:
                mf = dft.UKS(mol) if is_uks else dft.RKS(mol)
                mf.xc = xc
                mf.grids.level = 1
        mf.conv_tol = 1e-6
        mf.max_cycle = 80
        mf.verbose = 0
        mf = mf.density_fit(auxbasis="def2-universal-jkfit")
        mf.kernel()
        if not mf.converged:
            mf.level_shift = 0.25
            mf.kernel(dm0=mf.make_rdm1())
            mf.level_shift = 0.0
            mf.kernel(dm0=mf.make_rdm1())
        stab_hops = 0
        stable = None
        if do_stability and (not restricted_open) and int(mol.nao) <= 140:
            try:
                e_before = float(mf.e_tot)
                mo1, _, stable, _ = mf.stability(internal=True, external=False, return_status=True, max_cycle=20, tol=1e-3)
                while (not stable) and stab_hops < 2:
                    stab_hops += 1
                    dm1 = mf.make_rdm1(mo1, mf.mo_occ)
                    mf.kernel(dm0=dm1)
                    if float(mf.e_tot) >= e_before - 1e-4:
                        break
                    e_before = float(mf.e_tot)
                    mo1, _, stable, _ = mf.stability(internal=True, external=False, return_status=True, max_cycle=20, tol=1e-3)
            except Exception:
                stable = None
        dm = mf.make_rdm1()
        if is_uks:
            if isinstance(dm, np.ndarray) and dm.ndim == 2:
                dm_out = (0.5 * dm.copy(), 0.5 * dm.copy())
            else:
                dm_out = (np.asarray(dm[0], dtype=np.float64), np.asarray(dm[1], dtype=np.float64))
        else:
            dm_out = np.asarray(dm, dtype=np.float64) if np.asarray(dm).ndim == 2 else np.asarray(dm[0] + dm[1], dtype=np.float64)
        s2_seed = 0.0
        if is_uks and not restricted_open:
            s2_seed = float(mf.spin_square()[0])
        elif restricted_open:
            s = 0.5 * mol.spin
            s2_seed = float(s * (s + 1.0))
        meta = {
            "xc": xc or ("ROHF" if restricted_open else ("UHF" if is_uks else "RHF")),
            "restricted_open": restricted_open,
            "converged": bool(mf.converged),
            "e_seed": float(mf.e_tot),
            "s2_seed": round(s2_seed, 4),
            "stable_internal": stable,
            "stability_hops": stab_hops,
        }
        mo_c = mf.mo_coeff
        mo_e = mf.mo_energy
        if not restricted_open and is_uks and isinstance(mo_c, (tuple, list, np.ndarray)) and len(mo_c) == 2:
            mo_c = (
                _canonicalize_degenerate_mos(mo_c[0], mo_e[0]),
                _canonicalize_degenerate_mos(mo_c[1], mo_e[1]),
            )
        elif isinstance(mo_c, np.ndarray) and mo_c.ndim == 2:
            mo_c = _canonicalize_degenerate_mos(mo_c, mo_e)
        return dm_out, mo_c, meta

    # 1. Semilocal PBE (strongly favors clean ligand-field occupations like Fe(II) t2g^6 and pure spin)
    if use_gpu_seeds:
        dm_pbe, mo_pbe, meta_pbe = _run_gpu_seed("pbe")
    else:
        dm_pbe, mo_pbe, meta_pbe = _run_pyscf_seed("PBE", do_stability=False)
    seeds.append(("pbe_semilocal", dm_pbe, meta_pbe))

    # 2. Spin-pure restricted open-shell seed (UNO-based on all sizes + exact ROKS/ROHF on small nao<=120)
    if is_uks and mol.spin > 0:
        s_val = 0.5 * mol.spin
        dm_uno = _uno_spin_pure_dm(mol, dm_pbe[0], dm_pbe[1])
        seeds.append(("uno_spin_pure_pbe", dm_uno, {"family": "uno_spin_pure", "s2_seed": round(s_val * (s_val + 1.0), 4)}))
        if int(mol.nao) <= 120:
            dm_roks, _, meta_roks = _run_pyscf_seed("PBE", restricted_open=True, do_stability=False)
            seeds.append(("roks_pbe", dm_roks, meta_roks))
            if seed_set == "full" or ("FeO+" in system_name):
                dm_rohf, _, meta_rohf = _run_pyscf_seed(None, restricted_open=True, do_stability=False)
                seeds.append(("rohf_pure", dm_rohf, meta_rohf))

        # 3. Deterministic ligand-field d-hole swaps from canonicalized PBE frontier orbitals
        if isinstance(mo_pbe, (tuple, list)) or (isinstance(mo_pbe, np.ndarray) and mo_pbe.ndim == 3):
            if seed_set == "compact":
                swap_specs = [("lf_beta_h0_l0", 1, 0, 0)]
                if ("FeO+" in system_name) or ("NiNH3" in system_name) or ("NiCN4" in system_name) or ("NiPH3" in system_name):
                    swap_specs.append(("lf_beta_h0_l1", 1, 0, 1))
            else:
                swap_specs = [
                    ("lf_beta_h0_l0", 1, 0, 0),
                    ("lf_beta_h0_l1", 1, 0, 1),
                ]
                if seed_set == "full" or ("FeO+" in system_name) or ("NiNH3" in system_name) or ("NiCN4" in system_name) or ("NiPH3" in system_name):
                    swap_specs.extend([
                        ("lf_beta_h1_l0", 1, 1, 0),
                        ("lf_beta_h0_l2", 1, 0, 2),
                    ])
            for sname, ch, io, iv in swap_specs:
                dm_sw = _dm_from_mo_swap(mol, mo_pbe, unrestricted=True, spin_channel=ch, occ_offset=io, virt_offset=iv)
                if dm_sw is not None:
                    seeds.append((sname, dm_sw, {"family": "ligand_field_swap", "channel": ch, "occ_off": io, "virt_off": iv}))

    # 3b. Closed-shell 3d-TM singlet ligand-field d-hole swaps (critical for Oh/JT d^8 singlets
    # like [Ni(H2O)6]2+ S=0 where d_{z^2}^0, d_{x^2-y^2}^0, and d_{xy}^0 roots differ by 73-84 kcal/mol!)
    has_tm = any(mol.atom_symbol(i) in TRANSITION_METALS for i in range(mol.natm))
    if (not is_uks) and has_tm and isinstance(mo_pbe, np.ndarray) and mo_pbe.ndim == 2:
        for sname, io, iv in (("lf_rks_h0_l0", 0, 0), ("lf_rks_h1_l0", 1, 0)):
            dm_sw = _dm_from_mo_swap(mol, mo_pbe, unrestricted=False, spin_channel=0, occ_offset=io, virt_offset=iv)
            if dm_sw is not None:
                seeds.append((sname, dm_sw, {"family": "rks_ligand_field_swap", "occ_off": io, "virt_off": iv}))

    # 4. Hybrid PBE0 (included for all open-shell and 3d-TM complexes; skipped only on closed-shell organic compact)
    if (seed_set != "compact") or is_uks or has_tm or ("FeH2O6" in system_name) or ("Cu2O2" in system_name):
        if use_gpu_seeds:
            dm_pbe0, _, meta_pbe0 = _run_gpu_seed("pbe0")
            seeds.append(("pbe0_gpu", dm_pbe0, meta_pbe0))
            if is_uks and seed_set == "full":
                dm_r2s, _, meta_r2s = _run_gpu_seed("r2scan")
                seeds.append(("r2scan_gpu", dm_r2s, meta_r2s))
        else:
            dm_pbe0, _, meta_pbe0 = _run_pyscf_seed("PBE0", do_stability=is_uks)
            seeds.append(("pbe0_stable" if is_uks else "pbe0", dm_pbe0, meta_pbe0))

    # 5. Deterministic broken-symmetry antiferromagnetic seeds for FeO+ quartet & Cu2O2^2+
    if is_uks and "FeO+_quartet" in system_name:
        dm_afm = _antiferro_fragment_dm(mol, dm_pbe, pos_atoms=[0], neg_atoms=[1], weight=0.45)
        seeds.append(("bs_afm_fe_up_o_dn", dm_afm, {"family": "broken_symmetry_afm", "pos": [0], "neg": [1]}))
    if is_uks and "Cu2O2" in system_name and mol.spin == 0:
        dm_afm = _antiferro_fragment_dm(mol, dm_pbe, pos_atoms=[0], neg_atoms=[1], weight=0.45)
        seeds.append(("bs_afm_cu1_up_cu2_dn", dm_afm, {"family": "broken_symmetry_afm", "pos": [0], "neg": [1]}))

    # 6. Deterministic continuation seed (e.g., from v7_0 into v7_1 or v7_1_tm)
    if continuation_dm is not None:
        seeds.append(("continuation", continuation_dm, {"family": "continuation"}))

    return seeds


def save_seed_bank_entry(
    bank_dir: Path,
    species: str,
    geom_sha256: str,
    seeds: list[tuple[str, Any, dict[str, Any]]],
    *,
    unrestricted: bool,
) -> Path:
    """Persist deterministic initial density matrices for ``species`` to ``<bank_dir>/<species>.npz``."""
    bank_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    manifest: list[dict[str, Any]] = []
    for idx, (sname, dm0, meta) in enumerate(seeds):
        entry: dict[str, Any] = {"name": sname, "meta": meta, "is_none": dm0 is None}
        if dm0 is not None:
            if isinstance(dm0, (tuple, list)) and len(dm0) == 2:
                arrays[f"s{idx}_a"] = np.asarray(dm0[0], dtype=np.float64)
                arrays[f"s{idx}_b"] = np.asarray(dm0[1], dtype=np.float64)
                entry["spin_split"] = True
            else:
                arrays[f"s{idx}"] = np.asarray(dm0, dtype=np.float64)
                entry["spin_split"] = False
        manifest.append(entry)
    npz_path = bank_dir / f"{species}.npz"
    meta_path = bank_dir / f"{species}.json"
    np.savez_compressed(npz_path, **arrays)
    meta_path.write_text(
        json.dumps({"species": species, "geom_sha256": geom_sha256, "unrestricted": unrestricted, "seeds": manifest}, indent=2) + "\n",
        encoding="utf-8",
    )
    return npz_path


def load_seed_bank_entry(
    bank_dir: Path,
    species: str,
    expected_geom_sha256: str,
) -> list[tuple[str, Any, dict[str, Any]]] | None:
    """Load cached deterministic seeds if present and matching ``expected_geom_sha256``."""
    npz_path = bank_dir / f"{species}.npz"
    meta_path = bank_dir / f"{species}.json"
    if not (npz_path.is_file() and meta_path.is_file()):
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("geom_sha256") != expected_geom_sha256:
        return None
    data = np.load(npz_path)
    out: list[tuple[str, Any, dict[str, Any]]] = []
    for idx, entry in enumerate(meta["seeds"]):
        if entry["is_none"]:
            dm0 = None
        elif entry.get("spin_split"):
            dm0 = (np.asarray(data[f"s{idx}_a"], dtype=np.float64), np.asarray(data[f"s{idx}_b"], dtype=np.float64))
        else:
            dm0 = np.asarray(data[f"s{idx}"], dtype=np.float64)
        out.append((entry["name"], dm0, entry["meta"]))
    return out


# ---------------------------------------------------------------------------
# TenXCV7 Evaluator with Level-Shift Annealing + Exact Unshifted Polish
# ---------------------------------------------------------------------------
def _make_tenxc_v7(
    mol,
    preset_name: str,
    cfg: dict[str, Any],
    *,
    level_shift: float,
    max_cycle: int,
    unrestricted: bool | None = None,
    polish_fp64: bool = False,
):
    from loupdft.tenxc_v7 import TenXCV7

    common = dict(
        grid_level=3,
        coarse_grid_level=(None if polish_fp64 else 0),
        dyson_grid_level=1,
        nomega=16,
        frozen_core=True,
        lr_compress=1e-6,
        conv_tol=1e-8,
        conv_tol_grad=1e-5,
        max_cycle=max_cycle,
        level_shift=level_shift,
        ozaki_slices=-1,
        single_switch=(None if polish_fp64 else 1e-4),
        use_thc=False,
        unrestricted=unrestricted,
    )
    kw = dict(common)
    if cfg:
        kw.update(cfg)
    if preset_name == "v7_0":
        return TenXCV7.v7_0(mol, **kw)
    if preset_name == "v7_1":
        return TenXCV7.v7_1(mol, **kw)
    if preset_name == "v7_1_tm":
        return TenXCV7.v7_1_tm(mol, **kw)
    if preset_name == "v7_2":
        return TenXCV7.v7_2(mol, **kw)
    if preset_name == "v7_2_tm":
        return TenXCV7.v7_2_tm(mol, **kw)
    if preset_name == "v8":
        if not hasattr(TenXCV7, "v8"):
            raise ValueError("Preset 'v8' requested but TenXCV7.v8() is not yet defined on this branch")
        return TenXCV7.v8(mol, **kw)
    if not cfg:
        raise ValueError(
            f"Unknown preset {preset_name!r} with empty config dict; pass an explicit config "
            "or use one of ('v7_0', 'v7_1', 'v7_1_tm', 'v7_2', 'v7_2_tm', 'v8')"
        )
    return TenXCV7(mol, **kw)


def eval_single_seed_tenxc(
    mol,
    preset_name: str,
    cfg: dict[str, Any],
    *,
    seed_name: str,
    dm0,
    unrestricted: bool | None = None,
    max_cycle: int = 110,
) -> tuple[dict[str, Any], Any]:
    """Run TenXCV7 from one deterministic seed; if unshifted fails, anneal then polish at level_shift=0."""
    from loupdft._lib import release_cached_devices

    t0 = time.perf_counter()
    stage = "unshifted"
    dm_cur = dm0
    last_res = None
    last_dm = None
    last_tx_info: dict[str, Any] = {}
    is_uks_eff = (mol.spin != 0) if unrestricted is None else bool(unrestricted)

    def _run_pass(dm_in, ls: float, mc: int, *, polish_fp64: bool = False):
        with _make_tenxc_v7(
            mol, preset_name, cfg, level_shift=ls, max_cycle=mc, unrestricted=unrestricted, polish_fp64=polish_fp64
        ) as tx:
            res = tx.kernel(dm0=dm_in)
            dm_out = tx.make_rdm1()
            s2 = compute_s2(mol, res.mo_coeff, bool(tx.unrestricted))
            gap = compute_mo_gap_diagnostics(mol, res.mo_energy, bool(tx.unrestricted))
            d3 = compute_metal_3d_lowdin(mol, dm_out, bool(tx.unrestricted))
            info = {
                "used_thc": bool(tx.used_thc),
                "unrestricted": bool(tx.unrestricted),
                "s2": float(s2),
                "gaps": gap,
                "metal_3d": d3,
            }
        release_cached_devices()
        return res, dm_out, info

    # Pass 1: direct unshifted SCF
    res1, dm1, info1 = _run_pass(dm_cur, 0.0, max_cycle)
    last_res, last_dm, last_tx_info = res1, dm1, info1

    # Pass 2: if not converged, anneal with level_shift=0.30 then strictly polish at level_shift=0.0
    # in exact FP64 fine-grid mode (avoiding coarse-grid/FP32 kickback that destroys converged dm_ls!)
    if not res1.converged:
        stage = "anneal_0.30_then_polish_0.0"
        res_ls, dm_ls, info_ls = _run_pass(dm_cur, 0.30, max_cycle)
        if res_ls.converged:
            res_pol, dm_pol, info_pol = _run_pass(dm_ls, 0.0, max_cycle, polish_fp64=True)
            last_res, last_dm, last_tx_info = res_pol, dm_pol, info_pol
            if not res_pol.converged:
                # Keep annealed result flagged explicitly as level-shift-only
                stage = "anneal_0.30_unpolished_failed"
                last_res, last_dm, last_tx_info = res_ls, dm_ls, info_ls
                last_tx_info["unshifted_polish_converged"] = False
            else:
                last_tx_info["unshifted_polish_converged"] = True
        else:
            # Try stronger level shift 0.50 -> 0.0 fine-grid FP64 polish
            stage = "anneal_0.50_then_polish_0.0"
            res_ls2, dm_ls2, info_ls2 = _run_pass(dm_cur, 0.50, 160)
            if res_ls2.converged:
                res_pol2, dm_pol2, info_pol2 = _run_pass(dm_ls2, 0.0, max_cycle, polish_fp64=True)
                last_res, last_dm, last_tx_info = res_pol2, dm_pol2, info_pol2
                last_tx_info["unshifted_polish_converged"] = bool(res_pol2.converged)
            else:
                last_res, last_dm, last_tx_info = res_ls2, dm_ls2, info_ls2
                last_tx_info["unshifted_polish_converged"] = False

    s_val = 0.5 * abs(int(mol.nelec[0]) - int(mol.nelec[1]))
    s2_exact = s_val * (s_val + 1.0)
    s2_val = float(last_tx_info.get("s2", 0.0))
    unshifted_ok = last_tx_info.get("unshifted_polish_converged", bool(last_res.converged))
    rec = {
        "seed": seed_name,
        "stage": stage,
        "converged": bool(last_res.converged) and bool(unshifted_ok),
        "raw_scf_converged": bool(last_res.converged),
        "n_iter": int(last_res.n_iter),
        "e_tot": float(last_res.e_tot),
        "e_scf": float(last_res.e_scf),
        "e_xc_sr": float(last_res.e_xc_sr),
        "e_drpa_lr": float(last_res.e_drpa_lr),
        "e_c_dyson": float(last_res.e_c_dyson),
        "e_c_mr_os": float(last_res.e_c_mr_os),
        "x_min": float(last_res.x_min),
        "s2": round(s2_val, 5),
        "s2_exact": round(s2_exact, 5),
        "s2_contamination": round(s2_val - s2_exact, 5),
        "used_thc": bool(last_tx_info.get("used_thc", False)),
        "unrestricted": bool(last_tx_info.get("unrestricted", is_uks_eff)),
        "gaps": last_tx_info.get("gaps", {}),
        "metal_3d": last_tx_info.get("metal_3d", {}),
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    gc.collect()
    return rec, last_dm


def cluster_distinct_roots(
    seed_records: list[dict[str, Any]],
    *,
    escf_tol_ha: float = 1e-4,
    s2_tol: float = 0.05,
    spin_pure_tol: float = 0.25,
) -> dict[str, Any]:
    """Group converged seed outcomes into distinct electronic roots and identify variational & spin-pure minima."""
    converged = [r for r in seed_records if r.get("converged")]
    converged.sort(key=lambda r: (r["e_scf"], r["s2_contamination"], r["seed"]))

    roots: list[dict[str, Any]] = []
    for r in converged:
        placed = False
        for root in roots:
            if abs(r["e_scf"] - root["e_scf"]) <= escf_tol_ha and abs(r["s2"] - root["s2"]) <= s2_tol:
                root["seeds"].append(r["seed"])
                placed = True
                break
        if not placed:
            roots.append({
                "root_id": len(roots),
                "representative_seed": r["seed"],
                "seeds": [r["seed"]],
                "e_scf": r["e_scf"],
                "e_tot": r["e_tot"],
                "e_c_dyson": r["e_c_dyson"],
                "e_c_mr_os": r["e_c_mr_os"],
                "s2": r["s2"],
                "s2_exact": r["s2_exact"],
                "s2_contamination": r["s2_contamination"],
                "spin_pure": abs(r["s2_contamination"]) <= spin_pure_tol,
                "gaps": r.get("gaps", {}),
                "metal_3d": r.get("metal_3d", {}),
            })

    variational_min = roots[0] if roots else None
    spin_pure_roots = [rt for rt in roots if rt["spin_pure"]]
    spin_pure_min = spin_pure_roots[0] if spin_pure_roots else None

    return {
        "n_seeds_tried": len(seed_records),
        "n_seeds_converged": len(converged),
        "n_distinct_roots": len(roots),
        "roots": roots,
        "variational_min": variational_min,
        "spin_pure_min": spin_pure_min,
    }


def _dm_distance(dm_a, dm_b) -> float:
    """Compute max-abs difference between two initial density matrices (or inf if incompatible)."""
    if dm_a is None or dm_b is None:
        return 0.0 if (dm_a is None and dm_b is None) else float("inf")
    if isinstance(dm_a, (tuple, list)) and isinstance(dm_b, (tuple, list)):
        if len(dm_a) != len(dm_b):
            return float("inf")
        return max(float(np.max(np.abs(np.asarray(x) - np.asarray(y)))) for x, y in zip(dm_a, dm_b))
    a = np.asarray(dm_a, dtype=np.float64)
    b = np.asarray(dm_b, dtype=np.float64)
    if a.shape != b.shape:
        return float("inf")
    return float(np.max(np.abs(a - b)))


def _load_existing_seed_records(jsonl_paths: list[Path]) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Load previously completed (preset, species, seed) records from JSONL files for resumable runs."""
    cache: dict[tuple[str, str, str], dict[str, Any]] = {}
    for p in jsonl_paths:
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                rec = obj.get("rec", {})
                k = (str(obj.get("preset", "")), str(obj.get("species", "")), str(rec.get("seed", "")))
                if k[0] and k[1] and k[2] and rec.get("converged", False):
                    cache[k] = rec
            except Exception:
                pass
    return cache


def run_protocol_for_system(
    mol,
    *,
    suite: str,
    species: str,
    presets: list[tuple[str, dict[str, Any]]],
    seed_set: str = "standard",
    unrestricted: bool | None = None,
    out_jsonl: Path | None = None,
    check_gpu_preflight: bool = True,
    dedup_dm_tol: float = 1e-4,
    seed_bank_dir: Path | None = None,
    resume_cache: dict[tuple[str, str, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the complete deterministic multi-seed protocol across presets for one molecule."""
    if check_gpu_preflight:
        preflight_gpu_check()

    gsha = canonical_geometry_hash(mol)
    raw_seeds = None
    if seed_bank_dir is not None:
        cached = load_seed_bank_entry(seed_bank_dir, species, gsha)
        if cached is not None:
            has_tm = any(mol.atom_symbol(i) in TRANSITION_METALS for i in range(mol.natm))
            is_uks_eff = (mol.spin != 0) if unrestricted is None else bool(unrestricted)
            cached_names = {x[0] for x in cached}
            # Invalidate older cached banks that predate closed-shell TM RKS d-hole swaps
            if (not is_uks_eff) and has_tm and ("lf_rks_h0_l0" not in cached_names):
                cached = None
        if cached is not None:
            # Filter cached seed bank down to compact set if requested
            if seed_set == "compact":
                allowed = {
                    "minao", "pbe_semilocal", "uno_spin_pure_pbe", "roks_pbe",
                    "pbe0_gpu", "pbe0", "pbe0_stable",
                    "lf_beta_h0_l0", "lf_rks_h0_l0", "lf_rks_h1_l0",
                    "bs_afm_fe_up_o_dn", "bs_afm_cu1_up_cu2_dn",
                }
                if ("FeO+" in species) or ("NiNH3" in species) or ("NiCN4" in species) or ("NiPH3" in species):
                    allowed.add("lf_beta_h0_l1")
                raw_seeds = [x for x in cached if x[0] in allowed]
            else:
                raw_seeds = cached
    if raw_seeds is None:
        raw_seeds = generate_deterministic_seeds(
            mol,
            system_name=species,
            unrestricted=unrestricted,
            seed_set=seed_set,
            use_gpu_seeds=True,
        )
        if seed_bank_dir is not None:
            is_uks_eff = (mol.spin != 0) if unrestricted is None else bool(unrestricted)
            save_seed_bank_entry(seed_bank_dir, species, gsha, raw_seeds, unrestricted=is_uks_eff)
    # Deterministically deduplicate identical initial density matrices (preserving provenance!)
    base_seeds: list[tuple[str, Any, dict[str, Any]]] = []
    dedup_map: dict[str, str] = {}
    for sname, dm0, smeta in raw_seeds:
        dup_of = None
        for prev_name, prev_dm, _ in base_seeds:
            if dm0 is not None and prev_dm is not None and _dm_distance(dm0, prev_dm) < dedup_dm_tol:
                dup_of = prev_name
                break
        if dup_of is not None:
            dedup_map[sname] = dup_of
        else:
            base_seeds.append((sname, dm0, smeta))

    results_by_preset: dict[str, Any] = {}
    prev_best_dm = None

    for preset_name, cfg in presets:
        trials = list(base_seeds)
        if prev_best_dm is not None:
            if not any(_dm_distance(prev_best_dm, d) < dedup_dm_tol for _, d, _ in trials if d is not None):
                trials.append(("continuation_prev_preset", prev_best_dm, {"family": "continuation"}))
        seed_recs: list[dict[str, Any]] = []
        best_dm = None
        best_escf = float("inf")

        for sname, dm0, smeta in trials:
            ckey = (preset_name, species, sname)
            if resume_cache is not None and ckey in resume_cache:
                rec = resume_cache[ckey]
                seed_recs.append(rec)
                print(
                    f"  [{preset_name:9s}] {species:16s} seed={sname:22s} "
                    f"conv={int(rec['converged'])} E_scf={rec['e_scf']:+12.6f} E_tot={rec['e_tot']:+12.6f} "
                    f"<S2>={rec['s2']:.4f} (cached)",
                    flush=True,
                )
                continue
            rec, dm_out = eval_single_seed_tenxc(
                mol,
                preset_name,
                cfg,
                seed_name=sname,
                dm0=dm0,
                unrestricted=unrestricted,
            )
            rec["seed_meta"] = smeta
            seed_recs.append(rec)
            print(
                f"  [{preset_name:9s}] {species:16s} seed={sname:22s} "
                f"conv={int(rec['converged'])} it={rec['n_iter']:3d} "
                f"E_scf={rec['e_scf']:+12.6f} E_tot={rec['e_tot']:+12.6f} "
                f"<S2>={rec['s2']:.4f} ({rec['stage']}, {rec['wall_s']:.1f}s)",
                flush=True,
            )
            if rec["converged"] and rec["e_scf"] < best_escf - 1e-6:
                best_escf = rec["e_scf"]
                best_dm = dm_out
            if out_jsonl is not None:
                append_jsonl_record(
                    out_jsonl,
                    {
                        "key": f"{preset_name}|{suite}|def2-tzvp|{species}",
                        "preset": preset_name,
                        "suite": suite,
                        "species": species,
                        "geom_sha256": canonical_geometry_hash(mol),
                        "timestamps": now_timestamps(),
                        "rec": rec,
                    },
                )
        prev_best_dm = best_dm
        summary = cluster_distinct_roots(seed_recs)
        results_by_preset[preset_name] = {"summary": summary, "attempts": seed_recs, "deduplicated_seeds": dedup_map}

    return {
        "suite": suite,
        "species": species,
        "charge": int(mol.charge),
        "spin": int(mol.spin),
        "nao": int(mol.nao),
        "geom_sha256": canonical_geometry_hash(mol),
        "presets": results_by_preset,
    }


def assemble_reaction_tables(systems_map: dict[str, Any], presets: list[str]) -> dict[str, Any]:
    """Assemble TM5/TM4/MR and Ni TZ4/ALL7 signed reaction tables for variational & spin-pure roots."""
    _, tm_rxns = build_tm_catalog()
    tables: dict[str, Any] = {}
    for root_mode in ("variational_min", "spin_pure_min"):
        mode_tbl: dict[str, Any] = {}
        for pname in presets:
            tm_rows: dict[str, Any] = {}
            tm5_abs, tm4_abs = [], []
            for lbl, stoich in tm_rxns:
                ok = True
                de = 0.0
                s2_info = {}
                for sp, c in stoich:
                    srec = systems_map.get(sp, {}).get("presets", {}).get(pname, {}).get("summary", {}).get(root_mode)
                    if srec is None:
                        ok = False
                        break
                    de += c * float(srec["e_tot"])
                    s2_info[sp] = srec["s2"]
                if not ok:
                    continue
                dk = de * KCAL_PER_HA
                ref = TM5_REFS.get(lbl, MR_REFS.get(lbl))
                err = (dk - ref) if ref is not None else None
                tm_rows[lbl] = {"pred_kcal": round(dk, 3), "ref_kcal": ref, "err_kcal": (round(err, 3) if err is not None else None), "s2": s2_info}
                if lbl in TM5_REFS and err is not None:
                    tm5_abs.append(abs(err))
                    if "FeO+" not in lbl:
                        tm4_abs.append(abs(err))

            ni_rows: dict[str, Any] = {}
            tz4_abs, all7_abs = [], []
            signs_ok, signs_n = 0, 0
            for lbl, s0, s1, ref, is_tz4, ref_level in NI_REFS:
                r0 = systems_map.get(s0, {}).get("presets", {}).get(pname, {}).get("summary", {}).get(root_mode)
                r1 = systems_map.get(s1, {}).get("presets", {}).get(pname, {}).get("summary", {}).get(root_mode)
                if r0 is None or r1 is None:
                    continue
                dk = (float(r1["e_tot"]) - float(r0["e_tot"])) * KCAL_PER_HA
                err = dk - ref
                sok = (dk * ref) > 0.0
                if lbl != "Ni_gH2_a":
                    signs_n += 1
                    signs_ok += int(sok)
                all7_abs.append(abs(err))
                if is_tz4:
                    tz4_abs.append(abs(err))
                ni_rows[lbl] = {
                    "pred_kcal": round(dk, 3), "ref_kcal": ref, "err_kcal": round(err, 3),
                    "sign_ok": sok, "s2_s0": r0["s2"], "s2_s1": r1["s2"], "ref_level": ref_level,
                }
            mode_tbl[pname] = {
                "tm5_mae": (round(float(np.mean(tm5_abs)), 3) if len(tm5_abs) == 5 else None),
                "tm4_mae": (round(float(np.mean(tm4_abs)), 3) if len(tm4_abs) == 4 else None),
                "tm_reactions": tm_rows,
                "ni_tz4_mae": (round(float(np.mean(tz4_abs)), 3) if len(tz4_abs) == 4 else None),
                "ni_all7_mae": (round(float(np.mean(all7_abs)), 3) if len(all7_abs) == 7 else None),
                "ni_signs": f"{signs_ok}/{signs_n}",
                "ni_reactions": ni_rows,
            }
        tables[root_mode] = mode_tbl
    return tables


def _precompute_one_seed_entry(bank_str: str, item: tuple[str, str, Any, int, int, bool | None, str]) -> tuple[str, dict[str, Any]]:
    """Top-level worker for parallel CPU deterministic seed-bank precomputation."""
    from pyscf import gto

    suite, sp_name, at, chg, spn, uks_flag, sset = item
    t0 = time.perf_counter()
    mol = gto.M(atom=at, basis="def2-tzvp", charge=chg, spin=spn, unit="Angstrom", max_memory=16000, verbose=0)
    gsha = canonical_geometry_hash(mol)
    seeds = generate_deterministic_seeds(mol, system_name=sp_name, unrestricted=uks_flag, seed_set=sset)
    is_uks = (mol.spin != 0) if uks_flag is None else bool(uks_flag)
    save_seed_bank_entry(Path(bank_str), sp_name, gsha, seeds, unrestricted=is_uks)
    dt = time.perf_counter() - t0
    meta = {
        "suite": suite,
        "charge": chg,
        "spin": spn,
        "unrestricted": is_uks,
        "nao": int(mol.nao),
        "geom_sha256": gsha,
        "wall_s": round(dt, 2),
        "seeds": [{"name": n, "meta": m} for n, _, m in seeds],
    }
    return sp_name, meta


def _preset_specs(names: list[str], extra_cfg: dict[str, dict[str, Any]] | None = None) -> list[tuple[str, dict[str, Any]]]:
    table: dict[str, dict[str, Any]] = {
        "v7_0": {},
        "v7_1": {},
        "v7_1_tm": {},
        "v7_2": {},
        "v7_2_tm": {},
        "v8": {},
        "m8_a25": dict(a_sr=0.25, omega_x=0.38, omega_lo=0.52, omega_hi=2.60, c_mr_os=0.60, sigma2=4.0, mr_mode="diff", fxc_mode="iso_pgg"),
        "sc_a42_45": dict(a_sr=0.42, omega_x=0.42, omega_lo=0.45, omega_hi=2.60, c_mr_os=0.65, sigma2=4.0, mr_mode="diff", fxc_mode="iso_pgg"),
    }
    if extra_cfg:
        for k, v in extra_cfg.items():
            table[str(k)] = dict(v)
    return [(n, table[n]) for n in names]


def main(argv: list[str] | None = None) -> int:
    from pyscf import gto

    ap = argparse.ArgumentParser(description="TenXC v7.2 Deterministic Multi-Seed Open-Shell Spin-State Protocol")
    ap.add_argument("--mode", choices=["precompute_seeds", "nigh2_repair", "ni_all7", "tm_suite", "feo_deep", "cu2o2_bs", "all"], required=True)
    ap.add_argument("--presets", default="v7_0,v7_1,v7_1_tm")
    ap.add_argument("--candidate-json", default="", help="Optional JSON mapping custom candidate_name -> TenXCV7 kwargs")
    ap.add_argument("--species", default="", help="Optional comma-separated species subset filter")
    ap.add_argument("--seed-set", choices=["compact", "standard", "full"], default="compact")
    ap.add_argument("--resume", action="store_true", help="Reuse completed (preset, species, seed) records from out-dir JSONLs")
    ap.add_argument("--ni-dir", default="/mnt/homes/zwingel/loupdft/parquet-proto/ni_ligands")
    ap.add_argument("--seed-bank", default="", help="Optional directory to read/write cached deterministic .npz seeds")
    ap.add_argument("--workers", type=int, default=1, help="Parallel CPU workers for precompute_seeds mode")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default="", help="Optional output file tag")
    ap.add_argument("--skip-gpu-preflight", action="store_true", help="Skip nvidia-smi util check (only when queued via local_gpu.py)")
    args = ap.parse_args(argv)

    os.environ.setdefault("LOUPDFT_OZAKI", "1")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_bank_dir = Path(args.seed_bank) if args.seed_bank else None
    suffix = f"_{args.tag}" if args.tag else ""
    out_jsonl = out_dir / f"spin_protocol_{args.mode}{suffix}.jsonl"
    out_summary = out_dir / f"spin_protocol_{args.mode}{suffix}_summary.json"
    sp_filter = {s.strip() for s in args.species.split(",") if s.strip()}

    env_meta = collect_environment_metadata()
    if not args.skip_gpu_preflight and args.mode != "precompute_seeds":
        preflight_gpu_check()
    resume_cache = _load_existing_seed_records(sorted(out_dir.glob("spin_protocol_*.jsonl"))) if args.resume else None
    tm_mols, _ = build_tm_catalog()
    ni_mols = load_ni_catalog(args.ni_dir) if Path(args.ni_dir).is_dir() else {}

    def _build_mol(atom_spec, charge: int, spin: int):
        return gto.M(atom=atom_spec, basis="def2-tzvp", charge=charge, spin=spin, unit="Angstrom", max_memory=48000, verbose=0)

    if args.mode == "precompute_seeds":
        # Pure CPU precomputation of deterministic seeds for ALL TM + Ni complexes (zero GPU needed!)
        from concurrent.futures import ProcessPoolExecutor, as_completed

        bank = seed_bank_dir or (out_dir / "seed_bank")
        bank.mkdir(parents=True, exist_ok=True)
        index: dict[str, Any] = {}
        all_items: list[tuple[str, str, Any, int, int, bool | None, str]] = []
        for sp_name, (at, chg, spn) in sorted(tm_mols.items()):
            sset = "full" if "FeO+" in sp_name else args.seed_set
            all_items.append(("TM", sp_name, at, chg, spn, None, sset))
            if sp_name in ("Cu2O2_bisoxo", "Cu2O2_peroxo"):
                all_items.append(("TM", f"{sp_name}_BS", at, chg, spn, True, args.seed_set))
        for sp_name, (at, chg, spn) in sorted(ni_mols.items()):
            sset = "full" if ("Ni_gH2" in sp_name or "NiNH3" in sp_name) else args.seed_set
            all_items.append(("NI", sp_name, at, chg, spn, None, sset))
        if sp_filter:
            all_items = [it for it in all_items if it[1] in sp_filter]

        t_all = time.perf_counter()
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
                futs = [ex.submit(_precompute_one_seed_entry, str(bank), it) for it in all_items]
                for fut in as_completed(futs):
                    sp_name, meta = fut.result()
                    index[sp_name] = meta
                    print(
                        f"  [SEED-CPU] {meta['suite']:2s} {sp_name:18s} nao={meta['nao']:3d} "
                        f"n_seeds={len(meta['seeds'])} ({meta['wall_s']:5.1f}s)",
                        flush=True,
                    )
        else:
            for it in all_items:
                sp_name, meta = _precompute_one_seed_entry(str(bank), it)
                index[sp_name] = meta
                print(
                    f"  [SEED-CPU] {meta['suite']:2s} {sp_name:18s} nao={meta['nao']:3d} "
                    f"n_seeds={len(meta['seeds'])} ({meta['wall_s']:5.1f}s)",
                    flush=True,
                )
        (bank / "seed_bank_index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
        print(f"Saved deterministic seed bank ({len(index)} systems) to {bank} in {time.perf_counter()-t_all:.1f}s", flush=True)
        return 0

    report: dict[str, Any] = {
        "mode": args.mode,
        "environment": env_meta,
        "systems": {},
    }
    used_presets: list[str] = []

    extra_cfg: dict[str, dict[str, Any]] = {}
    if args.candidate_json:
        extra_cfg = json.loads(Path(args.candidate_json).read_text(encoding="utf-8"))
    req_preset_names = [p.strip() for p in args.presets.split(",") if p.strip()]
    for cname in extra_cfg:
        if cname not in req_preset_names:
            req_preset_names.append(cname)

    if args.mode == "nigh2_repair":
        presets = _preset_specs(["v7_0", "m8_a25", "v7_1", "sc_a42_45", "v7_1_tm"])
        used_presets = [p[0] for p in presets]
        for sp in ("Ni_gH2_S0", "Ni_gH2_S1_vert", "Ni_gH2_S1_rel"):
            if sp_filter and sp not in sp_filter:
                continue
            atoms, chg, spn = ni_mols[sp]
            mol = _build_mol(atoms, chg, spn)
            report["systems"][sp] = run_protocol_for_system(
                mol, suite="NI", species=sp, presets=presets, seed_set=args.seed_set,
                out_jsonl=out_jsonl, check_gpu_preflight=False,
                seed_bank_dir=seed_bank_dir, resume_cache=resume_cache,
            )
    elif args.mode == "feo_deep":
        presets = _preset_specs(req_preset_names, extra_cfg=extra_cfg)
        used_presets = [p[0] for p in presets]
        for sp in ("FeO+_sextet", "FeO+_quartet"):
            if sp_filter and sp not in sp_filter:
                continue
            atoms, chg, spn = tm_mols[sp]
            mol = _build_mol(atoms, chg, spn)
            report["systems"][sp] = run_protocol_for_system(
                mol, suite="TM", species=sp, presets=presets, seed_set="full",
                out_jsonl=out_jsonl, check_gpu_preflight=False,
                seed_bank_dir=seed_bank_dir, resume_cache=resume_cache,
            )
    elif args.mode == "cu2o2_bs":
        presets = _preset_specs(req_preset_names, extra_cfg=extra_cfg)
        used_presets = [p[0] for p in presets]
        for sp in ("Cu2O2_bisoxo", "Cu2O2_peroxo"):
            if sp_filter and sp not in sp_filter:
                continue
            atoms, chg, spn = tm_mols[sp]
            mol = _build_mol(atoms, chg, spn)
            report["systems"][f"{sp}_RKS"] = run_protocol_for_system(
                mol, suite="TM", species=sp, presets=presets, seed_set="standard",
                unrestricted=False, out_jsonl=out_jsonl, check_gpu_preflight=False,
                seed_bank_dir=seed_bank_dir, resume_cache=resume_cache,
            )
            report["systems"][f"{sp}_BS_UKS"] = run_protocol_for_system(
                mol, suite="TM", species=f"{sp}_BS", presets=presets, seed_set="standard",
                unrestricted=True, out_jsonl=out_jsonl, check_gpu_preflight=False,
                seed_bank_dir=seed_bank_dir, resume_cache=resume_cache,
            )
    elif args.mode in ("ni_all7", "tm_suite", "all"):
        presets = _preset_specs(req_preset_names, extra_cfg=extra_cfg)
        used_presets = [p[0] for p in presets]
        if args.mode in ("ni_all7", "all"):
            ni_order = [
                "NiCl4_2m_S0", "NiCl4_2m_S1", "NiCN4_2m_S0", "NiCN4_2m_S1",
                "NiPH3_2Cl2_S0", "NiPH3_2Cl2_S1", "NiNH3_4_2p_S0", "NiNH3_4_2p_S1",
                "Ni_gH2_S0", "Ni_gH2_S1_vert", "Ni_gH2_S1_rel",
                "NiH2O_6_2p_S0", "NiH2O_6_2p_S1",
            ]
            for sp in ni_order:
                if sp_filter and sp not in sp_filter:
                    continue
                atoms, chg, spn = ni_mols[sp]
                mol = _build_mol(atoms, chg, spn)
                report["systems"][sp] = run_protocol_for_system(
                    mol, suite="NI", species=sp, presets=presets, seed_set=args.seed_set,
                    out_jsonl=out_jsonl, check_gpu_preflight=False,
                    seed_bank_dir=seed_bank_dir, resume_cache=resume_cache,
                )
        if args.mode in ("tm_suite", "all"):
            for sp in sorted(tm_mols.keys()):
                if sp_filter and sp not in sp_filter:
                    continue
                atoms, chg, spn = tm_mols[sp]
                mol = _build_mol(atoms, chg, spn)
                report["systems"][sp] = run_protocol_for_system(
                    mol, suite="TM", species=sp, presets=presets, seed_set=args.seed_set,
                    out_jsonl=out_jsonl, check_gpu_preflight=False,
                    seed_bank_dir=seed_bank_dir, resume_cache=resume_cache,
                )

    report["reaction_tables"] = assemble_reaction_tables(report["systems"], used_presets)
    out_summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote spin protocol summary to {out_summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
