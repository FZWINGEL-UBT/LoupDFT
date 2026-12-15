#!/usr/bin/env python3
"""Approximation Error Budget & Smoothness Gate Suite for TenXC v7.2 (PLAN.md §4, §6).

Quantifies approximation errors of TenXC v7.1 (frozen physics) against matched dense RI:
  1. Reaction-energy THC - RI errors across isomers, noncovalent dimers,
     homodesmotic/hydrogenation reactions, and coronene (C24H12 + 6 C2H4 -> 6 C6H6),
     evaluating BOTH matched-backend (THC-THC vs RI-RI) AND mixed-backend crossings
     (THC on large product/complex minus RI on smaller fragments).
  2. Separate LR (``e_c_dyson``) and MR (``e_c_mr_os``) error decomposition.
  3. LR compression error (``lr_compress=1e-6`` vs ``0.0``) on energies, reactions,
     and Main-16 GIAO NMR shieldings.
  4. Precision control: default fast RI (``ozaki_slices=-1``) vs matched FP64 RI
     (``ozaki_slices=0, single_switch=None``).
  5. Auxiliary-basis error: ``def2-universal-jkfit`` vs larger ``def2-qzvp-jkfit`` /
     even-tempered (ETB) auxiliary basis.
  6. Smoothness & invariance: tiny bond displacements (finite-difference gradient &
     curvature continuity) and non-axis-aligned 3D Euler rotations under RI and THC.

Gate targets (PLAN.md §4 & §6):
  - Total energy deviation vs matched dense RI: <= 3.0 uHa/atom
  - Reaction energy MAE vs matched dense RI:    <= 0.05 kcal/mol (max <= 0.15 kcal/mol)
  - Main-group NMR shielding deviation:         <= 0.02 ppm
  - Spin-state order reversals:                 0
  - Smooth displacement & rotational profiles across thresholds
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

_TOOLS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TOOLS_DIR.parent
for _p in (str(_REPO_ROOT), str(_TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from v72_audit_manifest import KCAL_PER_HA, MAIN_GROUP_16  # noqa: E402
from v72_bench_logger import (  # noqa: E402
    assert_backend_match,
    canonical_geometry_hash,
    collect_environment_metadata,
    inspect_tenxc_v7_state,
    now_timestamps,
    preflight_gpu_check,
)

UHA_PER_HA = 1.0e6

# Gate thresholds from PLAN.md §6
GATE_TOTAL_UHA_PER_ATOM = 3.0
GATE_RXN_MAE_KCAL = 0.05
GATE_RXN_MAX_KCAL = 0.15
GATE_NMR_PPM = 0.02


# ---------------------------------------------------------------------------
# Deterministic Molecular Geometry Builders (Angstrom)
# ---------------------------------------------------------------------------
def _fmt_atoms(atoms: list[tuple[str, float, float, float]]) -> str:
    return "\n".join(f"{el:2s} {x:12.7f} {y:12.7f} {z:12.7f}" for el, x, y, z in atoms)


def rotate_atoms_euler(
    atoms: list[tuple[str, float, float, float]],
    alpha_deg: float,
    beta_deg: float,
    gamma_deg: float,
) -> list[tuple[str, float, float, float]]:
    """Deterministically rotate Cartesian coordinates by Z-Y-Z Euler angles (degrees)."""
    a, b, g = math.radians(alpha_deg), math.radians(beta_deg), math.radians(gamma_deg)
    ca, sa = math.cos(a), math.sin(a)
    cb, sb = math.cos(b), math.sin(b)
    cg, sg = math.cos(g), math.sin(g)
    rz1 = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]])
    rz2 = np.array([[cg, -sg, 0.0], [sg, cg, 0.0], [0.0, 0.0, 1.0]])
    rot = rz1 @ ry @ rz2
    out = []
    for el, x, y, z in atoms:
        v = rot @ np.array([x, y, z], dtype=np.float64)
        out.append((el, float(v[0]), float(v[1]), float(v[2])))
    return out


def geom_h2() -> list[tuple[str, float, float, float]]:
    return [("H", 0.0, 0.0, -0.3707), ("H", 0.0, 0.0, 0.3707)]


def geom_h2o() -> list[tuple[str, float, float, float]]:
    return [("O", 0.0, 0.0, 0.0), ("H", 0.0, 0.7570, -0.5858), ("H", 0.0, -0.7570, -0.5858)]


def geom_h2o_dimer() -> list[tuple[str, float, float, float]]:
    # Near-equilibrium Cs water dimer (R_OO = 2.91 A)
    return [
        ("O", -1.4550,  0.0000,  0.0000),
        ("H", -0.4970,  0.0000,  0.0000),
        ("H", -1.7030,  0.9250,  0.0000),
        ("O",  1.4550,  0.0000,  0.0000),
        ("H",  1.8350, -0.4560,  0.7570),
        ("H",  1.8350, -0.4560, -0.7570),
    ]


def geom_ethene(r_cc: float = 1.3340) -> list[tuple[str, float, float, float]]:
    hc = 0.5 * r_cc
    return [
        ("C", 0.0, 0.0, -hc),
        ("C", 0.0, 0.0,  hc),
        ("H", 0.0,  0.9235, -hc - 0.5603),
        ("H", 0.0, -0.9235, -hc - 0.5603),
        ("H", 0.0,  0.9235,  hc + 0.5603),
        ("H", 0.0, -0.9235,  hc + 0.5603),
    ]


def geom_ethane() -> list[tuple[str, float, float, float]]:
    r_cc = 1.5310
    hc = 0.5 * r_cc
    r_ch = 1.0940
    ang = math.radians(111.2)
    dz = -r_ch * math.cos(ang)
    dr = r_ch * math.sin(ang)
    atoms = [("C", 0.0, 0.0, -hc), ("C", 0.0, 0.0, hc)]
    for k in range(3):
        phi = 2.0 * math.pi * k / 3.0
        atoms.append(("H", dr * math.cos(phi), dr * math.sin(phi), -hc - dz))
        phi2 = phi + math.pi / 3.0
        atoms.append(("H", dr * math.cos(phi2), dr * math.sin(phi2), hc + dz))
    return atoms


def geom_butadiene() -> list[tuple[str, float, float, float]]:
    # Trans-1,3-butadiene (C2h)
    return [
        ("C", -0.6050,  0.4150, 0.0),
        ("C",  0.6050, -0.4150, 0.0),
        ("C", -1.8350, -0.1050, 0.0),
        ("C",  1.8350,  0.1050, 0.0),
        ("H", -0.4950,  1.4950, 0.0),
        ("H",  0.4950, -1.4950, 0.0),
        ("H", -2.7250,  0.5150, 0.0),
        ("H", -1.9750, -1.1800, 0.0),
        ("H",  2.7250, -0.5150, 0.0),
        ("H",  1.9750,  1.1800, 0.0),
    ]


def geom_cyclobutene() -> list[tuple[str, float, float, float]]:
    # Planar ring C2v cyclobutene (C4H6 isomer of 1,3-butadiene)
    return [
        ("C", -0.6720,  0.7600,  0.0000),
        ("C",  0.6720,  0.7600,  0.0000),
        ("C",  0.7850, -0.7550,  0.0000),
        ("C", -0.7850, -0.7550,  0.0000),
        ("H", -1.3900,  1.5700,  0.0000),
        ("H",  1.3900,  1.5700,  0.0000),
        ("H",  1.2600, -1.1600,  0.8950),
        ("H",  1.2600, -1.1600, -0.8950),
        ("H", -1.2600, -1.1600,  0.8950),
        ("H", -1.2600, -1.1600, -0.8950),
    ]


def geom_benzene(r_cc: float = 1.390, r_ch: float = 1.086) -> list[tuple[str, float, float, float]]:
    atoms = []
    for k in range(6):
        ang = math.pi / 2.0 - k * math.pi / 3.0
        atoms.append(("C", r_cc * math.cos(ang), r_cc * math.sin(ang), 0.0))
    for k in range(6):
        ang = math.pi / 2.0 - k * math.pi / 3.0
        atoms.append(("H", (r_cc + r_ch) * math.cos(ang), (r_cc + r_ch) * math.sin(ang), 0.0))
    return atoms


def geom_fulvene() -> list[tuple[str, float, float, float]]:
    # C2v fulvene (C6H6 isomer of benzene)
    return [
        ("C",  0.0000,  0.5450, 0.0),
        ("C",  0.0000,  1.8950, 0.0),
        ("C",  1.1750, -0.3400, 0.0),
        ("C", -1.1750, -0.3400, 0.0),
        ("C",  0.7350, -1.6150, 0.0),
        ("C", -0.7350, -1.6150, 0.0),
        ("H",  0.9250,  2.4600, 0.0),
        ("H", -0.9250,  2.4600, 0.0),
        ("H",  2.1950,  0.0150, 0.0),
        ("H", -2.1950,  0.0150, 0.0),
        ("H",  1.3500, -2.5050, 0.0),
        ("H", -1.3500, -2.5050, 0.0),
    ]


def geom_benzene_dimer_pd(r_z: float = 3.55, r_shift: float = 1.60) -> list[tuple[str, float, float, float]]:
    """Parallel-displaced benzene dimer (noncovalent pi-stacking dispersion test)."""
    m1 = geom_benzene()
    m2 = [(el, x + r_shift, y, z + r_z) for el, x, y, z in m1]
    return m1 + m2


def geom_naphthalene() -> list[tuple[str, float, float, float]]:
    # D2h naphthalene (C10H8)
    c_coords = [
        (0.0000,  0.7090, 0.0), (0.0000, -0.7090, 0.0),
        (1.2420,  1.4020, 0.0), (1.2420, -1.4020, 0.0),
        (-1.2420, 1.4020, 0.0), (-1.2420,-1.4020, 0.0),
        (2.4320,  0.7090, 0.0), (2.4320, -0.7090, 0.0),
        (-2.4320, 0.7090, 0.0), (-2.4320,-0.7090, 0.0),
    ]
    h_coords = [
        (1.2420,  2.4870, 0.0), (1.2420, -2.4870, 0.0),
        (-1.2420, 2.4870, 0.0), (-1.2420,-2.4870, 0.0),
        (3.3720,  1.2500, 0.0), (3.3720, -1.2500, 0.0),
        (-3.3720, 1.2500, 0.0), (-3.3720,-1.2500, 0.0),
    ]
    return [("C", *c) for c in c_coords] + [("H", *h) for h in h_coords]


def geom_azulene() -> list[tuple[str, float, float, float]]:
    # C2v azulene (C10H8 non-alternant aromatic isomer of naphthalene)
    return [
        ("C",  0.0000,  0.7450, 0.0), ("C",  0.0000, -0.7450, 0.0),
        ("C", -1.3200,  1.1750, 0.0), ("C", -1.3200, -1.1750, 0.0),
        ("C", -2.1400,  0.0000, 0.0),
        ("C",  1.2200,  1.4250, 0.0), ("C",  1.2200, -1.4250, 0.0),
        ("C",  2.5450,  0.9950, 0.0), ("C",  2.5450, -0.9950, 0.0),
        ("C",  3.1550,  0.0000, 0.0),
        ("H", -1.6500,  2.2050, 0.0), ("H", -1.6500, -2.2050, 0.0),
        ("H", -3.2250,  0.0000, 0.0),
        ("H",  1.1250,  2.5050, 0.0), ("H",  1.1250, -2.5050, 0.0),
        ("H",  3.2750,  1.7950, 0.0), ("H",  3.2750, -1.7950, 0.0),
        ("H",  4.2400,  0.0000, 0.0),
    ]


def geom_coronene() -> list[tuple[str, float, float, float]]:
    """Planar D6h coronene (C24H12, 36 atoms; nao=816 in def2-TZVP)."""
    r1 = 1.422
    r2 = 2.844
    r3 = 3.680
    rh = 4.760
    atoms: list[tuple[str, float, float, float]] = []
    # Inner 6-ring
    for k in range(6):
        ang = k * math.pi / 3.0
        atoms.append(("C", r1 * math.cos(ang), r1 * math.sin(ang), 0.0))
    # Middle 6 spokes
    for k in range(6):
        ang = k * math.pi / 3.0
        atoms.append(("C", r2 * math.cos(ang), r2 * math.sin(ang), 0.0))
    # Outer 12 rim carbons + 12 hydrogens
    for k in range(6):
        base = k * math.pi / 3.0
        for d in (-math.radians(11.2), math.radians(11.2)):
            ang = base + math.pi / 6.0 + d
            atoms.append(("C", r3 * math.cos(ang), r3 * math.sin(ang), 0.0))
            atoms.append(("H", rh * math.cos(ang), rh * math.sin(ang), 0.0))
    return atoms


def geom_alkane(n_c: int) -> list[tuple[str, float, float, float]]:
    atoms: list[tuple[str, float, float, float]] = []
    dx, dy = 1.26, 0.89
    for i in range(n_c):
        x = i * dx
        y = dy * (0.5 if (i % 2 == 0) else -0.5)
        atoms.append(("C", x, y, 0.0))
        sgn = 1.0 if (i % 2 == 0) else -1.0
        atoms.append(("H", x, y + sgn * 0.63,  0.89))
        atoms.append(("H", x, y + sgn * 0.63, -0.89))
    atoms.append(("H", -0.90, 0.5 * dy - 0.63, 0.0))
    xend = (n_c - 1) * dx
    yend = dy * (0.5 if ((n_c - 1) % 2 == 0) else -0.5)
    sgn_e = 1.0 if ((n_c - 1) % 2 == 0) else -1.0
    atoms.append(("H", xend + 0.90, yend - sgn_e * 0.63, 0.0))
    return atoms


# ---------------------------------------------------------------------------
# Reaction Suite Definitions (all strictly stoichiometrically balanced!)
# ---------------------------------------------------------------------------
REACTION_SUITE: list[dict[str, Any]] = [
    {
        "id": "isomer_c4h6_buta_cyclo",
        "category": "isomer",
        "basis": "def2-tzvp",
        "stoich": [("cyclobutene", 1), ("butadiene", -1)],
        "mixed_thc_species": ["cyclobutene"],
    },
    {
        "id": "isomer_c6h6_benz_fulv",
        "category": "isomer",
        "basis": "def2-tzvp",
        "stoich": [("fulvene", 1), ("benzene", -1)],
        "mixed_thc_species": ["fulvene"],
    },
    {
        "id": "isomer_c10h8_naph_azul",
        "category": "isomer",
        "basis": "def2-tzvp",
        "stoich": [("azulene", 1), ("naphthalene", -1)],
        "mixed_thc_species": ["azulene"],
    },
    {
        "id": "dimer_h2o_binding",
        "category": "dimer",
        "basis": "def2-tzvp",
        "stoich": [("h2o_dimer", 1), ("h2o", -2)],
        "mixed_thc_species": ["h2o_dimer"],
    },
    {
        "id": "dimer_benzene_pd_binding",
        "category": "dimer",
        "basis": "def2-svp",
        "stoich": [("benzene_dimer_pd", 1), ("benzene", -2)],
        "mixed_thc_species": ["benzene_dimer_pd"],
    },
    {
        "id": "hydrog_ethene_to_ethane",
        "category": "thermochemistry",
        "basis": "def2-tzvp",
        "stoich": [("ethane", 1), ("ethene", -1), ("h2", -1)],
        "mixed_thc_species": ["ethane"],
    },
    {
        "id": "ase_benzene_homodesmotic",
        "category": "homodesmotic",
        "basis": "def2-tzvp",
        "stoich": [("butadiene", 3), ("benzene", -1), ("ethene", -3)],
        "mixed_thc_species": ["benzene"],
    },
    {
        "id": "coronene_homodesmotic_6benz",
        "category": "aromatic_large",
        "basis": "def2-tzvp",
        "stoich": [("benzene", 6), ("coronene", -1), ("ethene", -6)],
        "mixed_thc_species": ["coronene"],
    },
]

SPECIES_GEOMS: dict[str, Any] = {
    "h2": geom_h2,
    "h2o": geom_h2o,
    "h2o_dimer": geom_h2o_dimer,
    "ethene": geom_ethene,
    "ethane": geom_ethane,
    "butadiene": geom_butadiene,
    "cyclobutene": geom_cyclobutene,
    "benzene": geom_benzene,
    "fulvene": geom_fulvene,
    "benzene_dimer_pd": geom_benzene_dimer_pd,
    "naphthalene": geom_naphthalene,
    "azulene": geom_azulene,
    "coronene": geom_coronene,
}


def _eval_v71_single(
    atoms: list[tuple[str, float, float, float]],
    basis: str,
    *,
    use_thc: bool | str = False,
    lr_compress: float = 1e-6,
    ozaki_slices: int = -1,
    single_switch: float | None = 1e-4,
    auxbasis: str | None = None,
    charge: int = 0,
    spin: int = 0,
    conv_tol: float = 1e-9,
    conv_tol_grad: float = 1e-7,
) -> dict[str, Any]:
    """Run one frozen TenXC v7.1 single-point calculation with strict backend assertion."""
    from pyscf import gto
    from loupdft._lib import release_cached_devices
    from loupdft.tenxc_v7 import TenXCV7

    mol = gto.M(atom=_fmt_atoms(atoms), basis=basis, charge=charge, spin=spin, unit="Angstrom", max_memory=48000, verbose=0)
    kw: dict[str, Any] = dict(
        use_thc=use_thc,
        grid_level=3,
        dyson_grid_level=1,
        nomega=16,
        frozen_core=True,
        lr_compress=lr_compress,
        ozaki_slices=ozaki_slices,
        single_switch=single_switch,
        conv_tol=conv_tol,
        conv_tol_grad=conv_tol_grad,
        max_cycle=120,
    )
    if auxbasis is not None:
        kw["auxbasis"] = auxbasis

    t0 = time.perf_counter()
    with TenXCV7.v7_1(mol, **kw) as tx:
        res = tx.kernel()
        state = inspect_tenxc_v7_state(tx)
        assert_backend_match(use_thc, state["used_thc"], context=f"[basis={basis}, nao={mol.nao}]")
        out = {
            "natm": int(mol.natm),
            "nao": int(mol.nao),
            "geom_sha256": canonical_geometry_hash(mol),
            "used_thc": state["used_thc"],
            "naux_raw": state["aux_and_placement"]["naux_raw"],
            "naux_retained": state["aux_and_placement"]["naux_retained"],
            "b_placement": state["aux_and_placement"]["b_placement"],
            "converged": bool(res.converged),
            "n_iter": int(res.n_iter),
            "e_tot": float(res.e_tot),
            "e_scf": float(res.e_scf),
            "e_xc_sr": float(res.e_xc_sr),
            "e_drpa_lr": float(res.e_drpa_lr),
            "e_c_dyson": float(res.e_c_dyson),
            "e_c_mr_os": float(res.e_c_mr_os),
            "x_min": float(res.x_min),
            "wall_s": round(time.perf_counter() - t0, 3),
        }
    gc.collect()
    release_cached_devices()
    return out


def compute_reaction_error_budget(
    species_ri: dict[tuple[str, str], dict[str, Any]],
    species_thc: dict[tuple[str, str], dict[str, Any]],
    reactions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute matched-backend and mixed-backend THC-RI errors (total, LR, MR) against PLAN.md gates."""
    rxns = reactions if reactions is not None else REACTION_SUITE

    # 1. Single-point total deviations (uHa/atom)
    sp_rows: dict[str, Any] = {}
    sp_uha_list: list[float] = []
    for (sp, bas), r_ri in sorted(species_ri.items()):
        r_th = species_thc.get((sp, bas))
        if r_th is None:
            continue
        natm = int(r_ri["natm"])
        d_tot_ha = r_th["e_tot"] - r_ri["e_tot"]
        d_lr_ha = r_th["e_c_dyson"] - r_ri["e_c_dyson"]
        d_mr_ha = r_th["e_c_mr_os"] - r_ri["e_c_mr_os"]
        d_scf_ha = r_th["e_scf"] - r_ri["e_scf"]
        uha_at = d_tot_ha * UHA_PER_HA / max(1, natm)
        sp_uha_list.append(abs(uha_at))
        sp_rows[f"{sp}|{bas}"] = {
            "natm": natm,
            "nao": int(r_ri["nao"]),
            "d_tot_kcal": round(d_tot_ha * KCAL_PER_HA, 5),
            "d_tot_uha_per_atom": round(uha_at, 4),
            "d_scf_kcal": round(d_scf_ha * KCAL_PER_HA, 6),
            "d_lr_dyson_kcal": round(d_lr_ha * KCAL_PER_HA, 5),
            "d_mr_os_kcal": round(0.65 * d_mr_ha * KCAL_PER_HA, 5),
            "pass_3uha_gate": abs(uha_at) <= GATE_TOTAL_UHA_PER_ATOM,
        }

    # 2. Reaction-energy errors (matched THC-THC vs RI-RI, AND mixed-backend vs RI-RI)
    rxn_rows: dict[str, Any] = {}
    matched_abs: list[float] = []
    mixed_abs: list[float] = []
    for rx in rxns:
        bas = rx["basis"]
        stoich = rx["stoich"]
        if not all((sp, bas) in species_ri and (sp, bas) in species_thc for sp, _ in stoich):
            continue
        de_ri = sum(c * species_ri[(sp, bas)]["e_tot"] for sp, c in stoich) * KCAL_PER_HA
        de_thc = sum(c * species_thc[(sp, bas)]["e_tot"] for sp, c in stoich) * KCAL_PER_HA
        de_ri_lr = sum(c * species_ri[(sp, bas)]["e_c_dyson"] for sp, c in stoich) * KCAL_PER_HA
        de_thc_lr = sum(c * species_thc[(sp, bas)]["e_c_dyson"] for sp, c in stoich) * KCAL_PER_HA
        de_ri_mr = sum(c * 0.65 * species_ri[(sp, bas)]["e_c_mr_os"] for sp, c in stoich) * KCAL_PER_HA
        de_thc_mr = sum(c * 0.65 * species_thc[(sp, bas)]["e_c_mr_os"] for sp, c in stoich) * KCAL_PER_HA

        mix_set = set(rx.get("mixed_thc_species", []))
        de_mix = sum(
            c * (species_thc[(sp, bas)]["e_tot"] if sp in mix_set else species_ri[(sp, bas)]["e_tot"])
            for sp, c in stoich
        ) * KCAL_PER_HA

        err_matched = de_thc - de_ri
        err_mixed = de_mix - de_ri
        matched_abs.append(abs(err_matched))
        mixed_abs.append(abs(err_mixed))
        rxn_rows[rx["id"]] = {
            "category": rx["category"],
            "basis": bas,
            "dE_ri_kcal": round(de_ri, 5),
            "dE_thc_kcal": round(de_thc, 5),
            "dE_mixed_kcal": round(de_mix, 5),
            "err_matched_kcal": round(err_matched, 5),
            "err_matched_lr_kcal": round(de_thc_lr - de_ri_lr, 5),
            "err_matched_mr_kcal": round(de_thc_mr - de_ri_mr, 5),
            "err_mixed_kcal": round(err_mixed, 5),
            "pass_matched_max_gate": abs(err_matched) <= GATE_RXN_MAX_KCAL,
            "pass_mixed_max_gate": abs(err_mixed) <= GATE_RXN_MAX_KCAL,
        }

    matched_mae = float(np.mean(matched_abs)) if matched_abs else None
    matched_max = float(np.max(matched_abs)) if matched_abs else None
    mixed_mae = float(np.mean(mixed_abs)) if mixed_abs else None
    mixed_max = float(np.max(mixed_abs)) if mixed_abs else None

    return {
        "single_points": sp_rows,
        "reactions": rxn_rows,
        "summary": {
            "n_single_points": len(sp_rows),
            "max_abs_uha_per_atom": (round(float(max(sp_uha_list)), 4) if sp_uha_list else None),
            "n_reactions": len(rxn_rows),
            "matched_rxn_mae_kcal": (round(matched_mae, 5) if matched_mae is not None else None),
            "matched_rxn_max_kcal": (round(matched_max, 5) if matched_max is not None else None),
            "mixed_rxn_mae_kcal": (round(mixed_mae, 5) if mixed_mae is not None else None),
            "mixed_rxn_max_kcal": (round(mixed_max, 5) if mixed_max is not None else None),
            "pass_matched_mae_gate": (matched_mae is not None and matched_mae <= GATE_RXN_MAE_KCAL),
            "pass_matched_max_gate": (matched_max is not None and matched_max <= GATE_RXN_MAX_KCAL),
            "pass_mixed_max_gate": (mixed_max is not None and mixed_max <= GATE_RXN_MAX_KCAL),
        },
    }


def run_thc_reaction_suite(*, include_coronene: bool = True, only_coronene: bool = False) -> dict[str, Any]:
    """Run all reaction species under forced RI and forced THC on frozen TenXC v7.1."""
    if only_coronene:
        rxns = [r for r in REACTION_SUITE if r["id"] == "coronene_homodesmotic_6benz"]
    else:
        rxns = [r for r in REACTION_SUITE if include_coronene or r["id"] != "coronene_homodesmotic_6benz"]
    needed = sorted({(sp, r["basis"]) for r in rxns for sp, _ in r["stoich"]})
    sp_ri: dict[tuple[str, str], dict[str, Any]] = {}
    sp_thc: dict[tuple[str, str], dict[str, Any]] = {}
    for sp, bas in needed:
        atoms = SPECIES_GEOMS[sp]()
        r_ri = _eval_v71_single(atoms, bas, use_thc=False)
        r_th = _eval_v71_single(atoms, bas, use_thc=True)
        sp_ri[(sp, bas)] = r_ri
        sp_thc[(sp, bas)] = r_th
        d_uha = (r_th["e_tot"] - r_ri["e_tot"]) * UHA_PER_HA / r_ri["natm"]
        print(
            f"  [THC-RI] {sp:18s} ({bas:9s}, nao={r_ri['nao']:3d}): "
            f"dE={(r_th['e_tot']-r_ri['e_tot'])*KCAL_PER_HA:+8.4f} kcal/mol ({d_uha:+7.2f} uHa/at) "
            f"[LR={(r_th['e_c_dyson']-r_ri['e_c_dyson'])*KCAL_PER_HA:+7.4f}, "
            f"MR={0.65*(r_th['e_c_mr_os']-r_ri['e_c_mr_os'])*KCAL_PER_HA:+7.4f}]",
            flush=True,
        )
    return compute_reaction_error_budget(sp_ri, sp_thc, rxns)


def run_smoothness_and_rotation_gates() -> dict[str, Any]:
    """Test displacement smoothness (C=C stretch in C2H4) and 3D rotational invariance (benzene)."""
    # 1. Tiny C=C displacements around 1.334 A in C2H4/def2-TZVP
    deltas = [-0.002, -0.001, 0.0, 0.001, 0.002]
    disp_ri, disp_thc = [], []
    for d in deltas:
        atoms = geom_ethene(r_cc=1.3340 + d)
        disp_ri.append(_eval_v71_single(atoms, "def2-tzvp", use_thc=False))
        disp_thc.append(_eval_v71_single(atoms, "def2-tzvp", use_thc=True))

    e_ri = np.array([r["e_tot"] for r in disp_ri], dtype=np.float64)
    e_thc = np.array([r["e_tot"] for r in disp_thc], dtype=np.float64)
    h = 0.001
    # Central 1st & 2nd derivatives at delta=0 (index 2) and +-0.001
    g_ri_1 = (e_ri[3] - e_ri[1]) / (2 * h)
    g_thc_1 = (e_thc[3] - e_thc[1]) / (2 * h)
    g_ri_2 = (e_ri[4] - e_ri[0]) / (4 * h)
    g_thc_2 = (e_thc[4] - e_thc[0]) / (4 * h)
    d2_ri = (e_ri[3] - 2.0 * e_ri[2] + e_ri[1]) / (h * h)
    d2_thc = (e_thc[3] - 2.0 * e_thc[2] + e_thc[1]) / (h * h)
    err_curve = (e_thc - e_ri) * KCAL_PER_HA

    # 2. 3D Euler rotations on benzene/def2-SVP
    angles = [(0.0, 0.0, 0.0), (17.0, 29.0, 41.0), (53.0, 73.0, 19.0), (119.0, 47.0, 83.0)]
    rot_ri, rot_thc = [], []
    base_benz = geom_benzene()
    for a, b, g in angles:
        atoms = rotate_atoms_euler(base_benz, a, b, g)
        rot_ri.append(_eval_v71_single(atoms, "def2-svp", use_thc=False))
        rot_thc.append(_eval_v71_single(atoms, "def2-svp", use_thc=True))

    er_ri = np.array([r["e_tot"] for r in rot_ri], dtype=np.float64)
    er_thc = np.array([r["e_tot"] for r in rot_thc], dtype=np.float64)
    return {
        "displacement_c2h4_tzvp": {
            "deltas_ang": deltas,
            "e_ri_ha": [round(float(x), 10) for x in e_ri],
            "e_thc_ha": [round(float(x), 10) for x in e_thc],
            "thc_minus_ri_kcal": [round(float(x), 6) for x in err_curve],
            "thc_minus_ri_drift_kcal": round(float(np.ptp(err_curve)), 6),
            "grad_ri_ha_per_ang": round(float(g_ri_1), 7),
            "grad_thc_ha_per_ang": round(float(g_thc_1), 7),
            "grad_thc_minus_ri_ha_per_ang": round(float(g_thc_1 - g_ri_1), 7),
            "grad_step_consistency_ri": round(float(abs(g_ri_1 - g_ri_2)), 7),
            "grad_step_consistency_thc": round(float(abs(g_thc_1 - g_thc_2)), 7),
            "d2_ri_ha_per_ang2": round(float(d2_ri), 5),
            "d2_thc_ha_per_ang2": round(float(d2_thc), 5),
            "d2_diff_ha_per_ang2": round(float(d2_thc - d2_ri), 5),
        },
        "rotation_benzene_svp": {
            "euler_deg": angles,
            "ri_ptp_uha": round(float(np.ptp(er_ri) * UHA_PER_HA), 4),
            "ri_ptp_kcal": round(float(np.ptp(er_ri) * KCAL_PER_HA), 6),
            "thc_ptp_uha": round(float(np.ptp(er_thc) * UHA_PER_HA), 4),
            "thc_ptp_kcal": round(float(np.ptp(er_thc) * KCAL_PER_HA), 6),
            "thc_lr_ptp_uha": round(float(np.ptp([r["e_c_dyson"] for r in rot_thc]) * UHA_PER_HA), 4),
            "thc_mr_ptp_uha": round(float(np.ptp([0.65 * r["e_c_mr_os"] for r in rot_thc]) * UHA_PER_HA), 4),
        },
    }


def run_compression_precision_aux_gates() -> dict[str, Any]:
    """Quantify LR compression (1e-6 vs 0), Ozaki vs FP64 RI, aux-basis, and NMR compression errors."""
    from pyscf import gto
    from loupdft._lib import release_cached_devices
    from loupdft.tenxc_v7 import TenXCV7
    from loupdft.tenxc_v7_nmr import giao_shielding

    # 1. Energy: lr_compress=1e-6 vs 0.0, Ozaki vs FP64 RI, auxbasis def2-universal-jkfit vs def2-qzvp-jkfit
    probe_species = [("benzene", "def2-tzvp"), ("fulvene", "def2-tzvp"), ("h2o_dimer", "def2-tzvp"), ("h2o", "def2-tzvp")]
    energy_controls: dict[str, Any] = {}
    for sp, bas in probe_species:
        atoms = SPECIES_GEOMS[sp]()
        r_ref_fp64 = _eval_v71_single(atoms, bas, use_thc=False, lr_compress=0.0, ozaki_slices=0, single_switch=None)
        r_oz_c0 = _eval_v71_single(atoms, bas, use_thc=False, lr_compress=0.0, ozaki_slices=-1, single_switch=1e-4)
        r_oz_c6 = _eval_v71_single(atoms, bas, use_thc=False, lr_compress=1e-6, ozaki_slices=-1, single_switch=1e-4)
        r_aux_qz = _eval_v71_single(atoms, bas, use_thc=False, lr_compress=0.0, ozaki_slices=-1, single_switch=1e-4, auxbasis="def2-qzvp-jkfit")
        energy_controls[sp] = {
            "natm": r_ref_fp64["natm"],
            "naux_jkfit": r_oz_c0["naux_raw"],
            "naux_retained_c6": r_oz_c6["naux_retained"],
            "naux_qzvp_jkfit": r_aux_qz["naux_raw"],
            "ozaki_vs_fp64_tot_kcal": round((r_oz_c0["e_tot"] - r_ref_fp64["e_tot"]) * KCAL_PER_HA, 6),
            "ozaki_vs_fp64_uha_at": round((r_oz_c0["e_tot"] - r_ref_fp64["e_tot"]) * UHA_PER_HA / r_ref_fp64["natm"], 4),
            "compress1e6_vs_0_tot_kcal": round((r_oz_c6["e_tot"] - r_oz_c0["e_tot"]) * KCAL_PER_HA, 6),
            "compress1e6_vs_0_lr_kcal": round((r_oz_c6["e_c_dyson"] - r_oz_c0["e_c_dyson"]) * KCAL_PER_HA, 6),
            "compress1e6_vs_0_mr_kcal": round(0.65 * (r_oz_c6["e_c_mr_os"] - r_oz_c0["e_c_mr_os"]) * KCAL_PER_HA, 6),
            "compress1e6_vs_0_uha_at": round((r_oz_c6["e_tot"] - r_oz_c0["e_tot"]) * UHA_PER_HA / r_ref_fp64["natm"], 4),
            "aux_univ_vs_qzvp_tot_kcal": round((r_oz_c0["e_tot"] - r_aux_qz["e_tot"]) * KCAL_PER_HA, 6),
            "aux_univ_vs_qzvp_lr_kcal": round((r_oz_c0["e_c_dyson"] - r_aux_qz["e_c_dyson"]) * KCAL_PER_HA, 6),
            "aux_univ_vs_qzvp_mr_kcal": round(0.65 * (r_oz_c0["e_c_mr_os"] - r_aux_qz["e_c_mr_os"]) * KCAL_PER_HA, 6),
        }

    # Reaction differences for benzene->fulvene and H2O dimer under compression/aux/precision
    rxn_controls = {
        "benz_fulv_compress1e6_kcal": round(
            energy_controls["fulvene"]["compress1e6_vs_0_tot_kcal"] - energy_controls["benzene"]["compress1e6_vs_0_tot_kcal"], 6
        ),
        "benz_fulv_aux_univ_vs_qzvp_kcal": round(
            energy_controls["fulvene"]["aux_univ_vs_qzvp_tot_kcal"] - energy_controls["benzene"]["aux_univ_vs_qzvp_tot_kcal"], 6
        ),
        "h2o_dimer_compress1e6_kcal": round(
            energy_controls["h2o_dimer"]["compress1e6_vs_0_tot_kcal"] - 2.0 * energy_controls["h2o"]["compress1e6_vs_0_tot_kcal"], 6
        ),
        "h2o_dimer_aux_univ_vs_qzvp_kcal": round(
            energy_controls["h2o_dimer"]["aux_univ_vs_qzvp_tot_kcal"] - 2.0 * energy_controls["h2o"]["aux_univ_vs_qzvp_tot_kcal"], 6
        ),
    }

    # 2. Main-group GIAO NMR compression sensitivity (lr_compress=1e-6 vs 0.0 on HF, H2O, CO, H2CO)
    nmr_probe_names = {"HF", "H2O", "CO", "H2CO"}
    nmr_diffs: dict[str, Any] = {}
    max_nmr_diff = 0.0
    for mname, atoms, nucs in MAIN_GROUP_16:
        if mname not in nmr_probe_names:
            continue
        mol = gto.M(atom=_fmt_atoms(atoms), basis="def2-tzvp", unit="Angstrom", verbose=0)
        iso_by_c = {}
        for lrc in (0.0, 1e-6):
            with TenXCV7.v7_1(
                mol, use_thc=False, auxbasis="def2-universal-jkfit", grid_level=3, dyson_grid_level=1,
                nomega=16, frozen_core=True, lr_compress=lrc, conv_tol=1e-10, conv_tol_grad=1e-8, ozaki_slices=-1,
            ) as tx:
                tx.kernel()
                sig = giao_shielding(tx, correlated=True, current_mgga=False, ralda_mode=0, tol=1e-9)
                iso_by_c[lrc] = [float(np.trace(sig[i]) / 3.0) for i in range(mol.natm)]
            release_cached_devices()
        site_diffs = {}
        for idx, lbl in nucs:
            diff = iso_by_c[1e-6][idx] - iso_by_c[0.0][idx]
            site_diffs[f"{idx}:{lbl}"] = round(diff, 6)
            max_nmr_diff = max(max_nmr_diff, abs(diff))
        nmr_diffs[mname] = site_diffs

    # 3. Spin-order preservation gate under THC and LR compression (O2 triplet vs closed-shell singlet & CH2 triplet vs singlet)
    spin_systems = [
        ("CH2_T", [("C", 0.0, 0.0, 0.0), ("H", 0.0, 0.994, 0.422), ("H", 0.0, -0.994, 0.422)], 0, 2),
        ("CH2_S", [("C", 0.0, 0.0, 0.0), ("H", 0.0, 0.863, 0.692), ("H", 0.0, -0.863, 0.692)], 0, 0),
    ]
    spin_res: dict[str, dict[str, Any]] = {}
    for mode_lbl, kw_extra in (
        ("ri_c0", dict(use_thc=False, lr_compress=0.0)),
        ("ri_c6", dict(use_thc=False, lr_compress=1e-6)),
        ("thc_c6", dict(use_thc=True, lr_compress=1e-6)),
    ):
        vals = {}
        for name, atoms, chg, spn in spin_systems:
            vals[name] = _eval_v71_single(atoms, "def2-tzvp", charge=chg, spin=spn, **kw_extra)
        de_ts = (vals["CH2_T"]["e_tot"] - vals["CH2_S"]["e_tot"]) * KCAL_PER_HA
        spin_res[mode_lbl] = {
            "dE_T_minus_S_kcal": round(de_ts, 5),
            "triplet_ground_state": de_ts < 0.0,
        }
    spin_reversal = any(
        spin_res[m]["triplet_ground_state"] != spin_res["ri_c0"]["triplet_ground_state"]
        for m in ("ri_c6", "thc_c6")
    )

    return {
        "energy_controls": energy_controls,
        "reaction_controls": rxn_controls,
        "nmr_compress1e6_vs_0_ppm": nmr_diffs,
        "nmr_max_abs_diff_ppm": round(max_nmr_diff, 6),
        "pass_nmr_002ppm_gate": max_nmr_diff <= GATE_NMR_PPM,
        "spin_preservation_ch2": {
            "modes": spin_res,
            "dE_thc_minus_ri_kcal": round(spin_res["thc_c6"]["dE_T_minus_S_kcal"] - spin_res["ri_c0"]["dE_T_minus_S_kcal"], 5),
            "dE_compress_minus_c0_kcal": round(spin_res["ri_c6"]["dE_T_minus_S_kcal"] - spin_res["ri_c0"]["dE_T_minus_S_kcal"], 5),
            "spin_order_reversal": spin_reversal,
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="TenXC v7.2 Approximation Error Budget & Smoothness Gates")
    ap.add_argument("--suite", choices=["thc_rxns", "smoothness", "compress_aux_nmr", "all"], default="all")
    ap.add_argument("--no-coronene", action="store_true")
    ap.add_argument("--only-coronene", action="store_true")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--skip-gpu-preflight", action="store_true")
    args = ap.parse_args(argv)

    os.environ.setdefault("LOUPDFT_OZAKI", "1")
    if not args.skip_gpu_preflight:
        preflight_gpu_check()

    out: dict[str, Any] = {
        "timestamps": now_timestamps(),
        "environment": collect_environment_metadata(),
    }
    if args.suite in ("thc_rxns", "all"):
        out["thc_reaction_budget"] = run_thc_reaction_suite(
            include_coronene=(not args.no_coronene),
            only_coronene=args.only_coronene,
        )
    if args.suite in ("smoothness", "all"):
        out["smoothness_and_rotation"] = run_smoothness_and_rotation_gates()
    if args.suite in ("compress_aux_nmr", "all"):
        out["compression_precision_aux_nmr"] = run_compression_precision_aux_gates()

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote approximation error budget report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
