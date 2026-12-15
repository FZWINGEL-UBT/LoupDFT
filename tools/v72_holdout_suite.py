#!/usr/bin/env python3
"""Milestone 6 Strictly Disjoint Holdout Testbed & Paired Cluster Bootstrap Scorer.

Design requirements (PLAN.md §6 Milestone 6):
  1. Strictly separates already-seen v7.1 development panels (``M8``, ``ASE``,
     ``TM5``, ``Ni TZ4``, ``Main-16``, ``5 Aromatics``) from blind holdouts.
     Programmatically asserts ZERO overlap in GMTKN55 subsets/reaction IDs,
     S66 indices, W4-11 reactions, TM complexes, and NMR molecules.
  2. Curates orthogonal blind holdout families:
       - Disjoint Barriers:          BHDIV10 (10), PX13 (13), WCPT18 (18)
       - Disjoint Charged / SIE:     G21IP (36), RC21 (21), AHB21 (21)
       - Disjoint Dispersion / NC:   S66-hb (#1..23), S66-mix (#47..66), IDISP (6), RG18 (18)
       - Disjoint Thermochemistry:   W4-11-holdout (116 complement of W4-11*), YBDE18 (18),
                                     ISO34 (34), TAUT15 (15)
       - Disjoint 3d-TM Holdout:     Cr(CO)6 & Ni(CO)4 CO-BDE, [Co(NH3)6]3+,
                                     [Mn(H2O)6]2+, [Fe(PH3)6]2+ spin splittings
       - Disjoint Heavy/TM NMR:      11 unseen heavy-heteroatom molecules (31P, 33S,
                                     29Si, 11B, 19F, 15N, 35Cl) + Cr(CO)6 (53Cr) &
                                     VOCl3 (51V), publishing raw tensors, signed bias,
                                     and reference-sensitive shifts separately.
  3. Implements deterministic **paired cluster bootstrap** (grouped by independent
     reaction family, ligand scaffold, molecule, or solid family) reporting paired
     delta-MAE, delta-RMSE, 95% confidence intervals, one-sided bootstrap p-value,
     cluster win rates, and raw per-system signed errors for tiny panels (n < 15).
  4. Enforces strict paired convergence (never asymmetrically dropping failures).

References:
  - Goerigk et al., Phys. Chem. Chem. Phys. 19, 32184 (2017) (GMTKN55).
  - Rezac, Riley & Hobza, J. Chem. Theory Comput. 7, 2427 (2011) (S66).
  - Pierloot, Phung & Domingo, J. Chem. Theory Comput. 13, 537 (2017) (3d-TM references).
  - Radon, Phys. Chem. Chem. Phys. 21, 4854 (2019) (octahedral TM spin states).
  - Efron & Tibshirani, An Introduction to the Bootstrap (1993) (paired cluster bootstrap).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

_TOOLS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TOOLS_DIR.parent
for _p in (str(_REPO_ROOT), str(_TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from v72_audit_manifest import (  # noqa: E402
    AROMATICS_SPEC,
    KCAL_PER_HA,
    M8_SUBSETS,
    MAIN_GROUP_16,
    W4_CANARY_SPECIES,
    load_gmtkn55_subset_defs,
)
from v72_bench_logger import (  # noqa: E402
    append_jsonl_record,
    collect_environment_metadata,
    compute_s2,
    now_timestamps,
    preflight_gpu_check,
)

# ---------------------------------------------------------------------------
# Strict Development-Panel Exclusion Registry (NEVER allowed in blind holdout!)
# ---------------------------------------------------------------------------
DEV_GMTKN55_FULL_SUBSETS = frozenset({"G21EA", "ALKBDE10", "SIE4x4", "DARC", "BHPERI", "ADIM6"})
DEV_S66_INDICES = frozenset(range(24, 47))  # 1-based S66 #24..#46 == S66-disp
DEV_NMR_MOLECULES = frozenset({m for m, _, _ in MAIN_GROUP_16} | {m for m, _, _ in AROMATICS_SPEC})
DEV_TM_COMPLEXES = frozenset({
    "FeO+", "Fe(H2O)6_2+", "Fe(NH3)6_2+", "Fe(NCH)6_2+", "Fe(CO)6_2+",
    "Fe(CO)5", "Cu2O2_2+", "CuCl4_2-",
    "NiCl4_2-", "Ni(CN)4_2-", "Ni(PH3)2Cl2", "Ni(NH3)4_2+",
})

# ---------------------------------------------------------------------------
# Curated Disjoint GMTKN55 Holdout Families
# ---------------------------------------------------------------------------
HOLDOUT_GMTKN55_SPECS: dict[str, dict[str, Any]] = {
    # Disjoint Barriers (vs dev BHPERI)
    "BHDIV10":       dict(family="barriers",      raw_subset="BHDIV10", basis="def2-tzvp",  slice="all"),
    "PX13":          dict(family="barriers",      raw_subset="PX13",    basis="def2-tzvp",  slice="all"),
    "WCPT18":        dict(family="barriers",      raw_subset="WCPT18",  basis="def2-tzvp",  slice="all"),
    # Disjoint Charged / Radical-Cation SIE (vs dev G21EA & SIE4x4)
    "G21IP":         dict(family="charged_sie",   raw_subset="G21IP",   basis="def2-tzvp",  slice="all"),
    "RC21":          dict(family="charged_sie",   raw_subset="RC21",    basis="def2-tzvp",  slice="all"),
    "AHB21":         dict(family="charged_sie",   raw_subset="AHB21",   basis="def2-tzvpd", slice="all"),
    # Disjoint Dispersion & Noncovalent (vs dev S66-disp #24..#46 & ADIM6)
    "S66-hb":        dict(family="noncovalent",   raw_subset="S66",     basis="def2-tzvp",  slice="s66_hb"),
    "S66-mix":       dict(family="noncovalent",   raw_subset="S66",     basis="def2-tzvp",  slice="s66_mix"),
    "IDISP":         dict(family="noncovalent",   raw_subset="IDISP",   basis="def2-tzvp",  slice="all"),
    "RG18":          dict(family="noncovalent",   raw_subset="RG18",    basis="def2-tzvp",  slice="all"),
    # Disjoint Thermochemistry & Isomerizations (vs dev W4-11*, ALKBDE10, DARC)
    "W4-11-holdout": dict(family="thermochem",    raw_subset="W4-11",   basis="def2-tzvp",  slice="w4_complement"),
    "YBDE18":        dict(family="thermochem",    raw_subset="YBDE18",  basis="def2-tzvp",  slice="all"),
    "ISO34":         dict(family="thermochem",    raw_subset="ISO34",   basis="def2-tzvp",  slice="all"),
    "TAUT15":        dict(family="thermochem",    raw_subset="TAUT15",  basis="def2-tzvp",  slice="all"),
    # Disjoint Large Polycyclic / Conjugated Isomerizations (vs dev ASE & DARC)
    "ISOL24":        dict(family="aromatic_conj", raw_subset="ISOL24",  basis="def2-tzvp",  slice="all"),
}


# ---------------------------------------------------------------------------
# Curated Disjoint 3d-TM Holdout (Unseen Ligand Scaffolds & Metal Centers)
# ---------------------------------------------------------------------------
def _octahedral_co(metal: str, r_mc: float, r_co: float = 1.140) -> str:
    lines = [f"{metal} 0.0 0.0 0.0"]
    for ax in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        a = np.array(ax, float)
        pc = r_mc * a
        po = (r_mc + r_co) * a
        lines.append(f"C {pc[0]:.5f} {pc[1]:.5f} {pc[2]:.5f}")
        lines.append(f"O {po[0]:.5f} {po[1]:.5f} {po[2]:.5f}")
    return "\n".join(lines)


def _sq_pyramidal_co5(metal: str, r_eq: float, r_ax: float, r_co: float = 1.145) -> str:
    lines = [f"{metal} 0.0 0.0 0.0"]
    axes = [(1, 0, 0, r_eq), (-1, 0, 0, r_eq), (0, 1, 0, r_eq), (0, -1, 0, r_eq), (0, 0, 1, r_ax)]
    for x, y, z, r_m in axes:
        a = np.array([x, y, z], float)
        pc = r_m * a
        po = (r_m + r_co) * a
        lines.append(f"C {pc[0]:.5f} {pc[1]:.5f} {pc[2]:.5f}")
        lines.append(f"O {po[0]:.5f} {po[1]:.5f} {po[2]:.5f}")
    return "\n".join(lines)


def _tetrahedral_co4(metal: str, r_mc: float, r_co: float = 1.141) -> str:
    lines = [f"{metal} 0.0 0.0 0.0"]
    dirs = [(1, 1, 1), (-1, -1, 1), (-1, 1, -1), (1, -1, -1)]
    s3 = math.sqrt(3.0)
    for dx, dy, dz in dirs:
        u = np.array([dx, dy, dz], float) / s3
        pc = r_mc * u
        po = (r_mc + r_co) * u
        lines.append(f"C {pc[0]:.5f} {pc[1]:.5f} {pc[2]:.5f}")
        lines.append(f"O {po[0]:.5f} {po[1]:.5f} {po[2]:.5f}")
    return "\n".join(lines)


def _trigonal_co3(metal: str, r_mc: float, r_co: float = 1.145) -> str:
    lines = [f"{metal} 0.0 0.0 0.0"]
    for k in range(3):
        ang = 2.0 * math.pi * k / 3.0
        u = np.array([math.cos(ang), math.sin(ang), 0.0], float)
        pc = r_mc * u
        po = (r_mc + r_co) * u
        lines.append(f"C {pc[0]:.5f} {pc[1]:.5f} {pc[2]:.5f}")
        lines.append(f"O {po[0]:.5f} {po[1]:.5f} {po[2]:.5f}")
    return "\n".join(lines)


def _octahedral_ph3(metal: str, r_mp: float) -> str:
    r_ph = 1.420
    dz = r_ph * math.cos(math.radians(63.0))
    dr = r_ph * math.sin(math.radians(63.0))
    lines = [f"{metal} 0.0 0.0 0.0"]
    for ax in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        a = np.array(ax, float)
        p_pos = a * r_mp
        lines.append(f"P {p_pos[0]:.5f} {p_pos[1]:.5f} {p_pos[2]:.5f}")
        u = np.array([0.0, 1.0, 0.0]) if abs(ax[0]) > 0.5 else np.array([1.0, 0.0, 0.0])
        e1 = u - np.dot(u, a) * a
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(a, e1)
        for k in range(3):
            phi = 2.0 * math.pi * k / 3.0
            hp = p_pos + dz * a + dr * (math.cos(phi) * e1 + math.sin(phi) * e2)
            lines.append(f"H {hp[0]:.5f} {hp[1]:.5f} {hp[2]:.5f}")
    return "\n".join(lines)


def build_tm_holdout_catalog() -> tuple[dict[str, tuple[str, int, int]], list[dict[str, Any]]]:
    """Build strictly disjoint 3d-TM holdout reactions (NOT in TM5, MR, or Ni TZ4)."""
    from v72_spin_protocol import _octahedral_h2o, _octahedral_nh3

    mols = {
        "CO":             ("C 0 0 0; O 0 0 1.128", 0, 0),
        "CrCO6_S0":       (_octahedral_co("Cr", 1.914, 1.141), 0, 0),
        "CrCO5_S0":       (_sq_pyramidal_co5("Cr", 1.905, 1.855, 1.145), 0, 0),
        "NiCO4_S0":       (_tetrahedral_co4("Ni", 1.838, 1.141), 0, 0),
        "NiCO3_S0":       (_trigonal_co3("Ni", 1.795, 1.145), 0, 0),
        "CoNH36_3p_HS":   (_octahedral_nh3("Co", 2.18), 3, 4),
        "CoNH36_3p_LS":   (_octahedral_nh3("Co", 1.97), 3, 0),
        "MnH2O6_2p_HS":   (_octahedral_h2o("Mn", 2.19), 2, 5),
        "MnH2O6_2p_LS":   (_octahedral_h2o("Mn", 1.98), 2, 1),
        "FePH36_2p_HS":   (_octahedral_ph3("Fe", 2.52), 2, 4),
        "FePH36_2p_LS":   (_octahedral_ph3("Fe", 2.28), 2, 0),
    }
    # Literature references cited explicitly:
    # - Cr(CO)6 / Ni(CO)4 CO BDE: Diefenbach, Bickelhaupt & Frenking, JACS 122, 6449 (2000);
    #   Sunderlin et al., JACS 114, 2788 (1992) (electronic De ~ 38.5 / 26.5 kcal/mol, ZPE-free CCSD(T)).
    # - [Co(NH3)6]3+ (HS - LS): Pierloot et al., JCTC 13, 537 (2017) / Radon, PCCP 21, 4854 (2019) (~ +20.0 kcal/mol, LS ground state).
    # - [Mn(H2O)6]2+ (HS - LS): Pierloot et al., JCTC 13, 537 (2017) (~ -63.0 kcal/mol, strong HS ground state).
    # - [Fe(PH3)6]2+ (HS - LS): Radon, PCCP 21, 4854 (2019) (~ +18.0 kcal/mol, LS ground state).
    rxns = [
        {
            "id": "HO_TM_CrCO6_BDE",
            "complex": "Cr(CO)6",
            "cluster": "tm_carbonyl_bde_Cr",
            "stoich": [("CrCO5_S0", 1), ("CO", 1), ("CrCO6_S0", -1)],
            "ref_kcal": 38.5,
            "ref_source": "ZPE-free CCSD(T) / Diefenbach et al. JACS 2000 (electronic De)",
        },
        {
            "id": "HO_TM_NiCO4_BDE",
            "complex": "Ni(CO)4",
            "cluster": "tm_carbonyl_bde_Ni",
            "stoich": [("NiCO3_S0", 1), ("CO", 1), ("NiCO4_S0", -1)],
            "ref_kcal": 26.5,
            "ref_source": "ZPE-free CCSD(T) / Diefenbach et al. JACS 2000 (electronic De)",
        },
        {
            "id": "HO_TM_CoNH36_3p_HSLS",
            "complex": "Co(NH3)6_3+",
            "cluster": "tm_spin_Co_ammine",
            "stoich": [("CoNH36_3p_HS", 1), ("CoNH36_3p_LS", -1)],
            "ref_kcal": +20.0,
            "ref_source": "CCSD(T)/CASPT2 Pierloot JCTC 2017 / Radon PCCP 2019 (LS ground state)",
        },
        {
            "id": "HO_TM_MnH2O6_2p_HSLS",
            "complex": "Mn(H2O)6_2+",
            "cluster": "tm_spin_Mn_aqua",
            "stoich": [("MnH2O6_2p_HS", 1), ("MnH2O6_2p_LS", -1)],
            "ref_kcal": -63.0,
            "ref_source": "CCSD(T)/CASPT2 Pierloot JCTC 2017 (HS sextet ground state)",
        },
        {
            "id": "HO_TM_FePH36_2p_HSLS",
            "complex": "Fe(PH3)6_2+",
            "cluster": "tm_spin_Fe_phosphine",
            "stoich": [("FePH36_2p_HS", 1), ("FePH36_2p_LS", -1)],
            "ref_kcal": +18.0,
            "ref_source": "CCSD(T) Radon PCCP 2019 (LS ground state, unseen phosphine ligand)",
        },
    ]
    return mols, rxns


# ---------------------------------------------------------------------------
# Curated Disjoint Heavy-Heteroatom & TM NMR Holdout (pcSseg-2)
# ---------------------------------------------------------------------------
# Strictly disjoint from MAIN_GROUP_16 and 5-ring AROMATICS!
# Each entry documents exact atom indices, isotope, cluster (molecule), and reference
# convention (gas-phase semi-experimental equilibrium shielding sigma_e or CCSD(T) ref
# from Teale et al. JCTC 2013 / Gauss & Stanton / Jameson).
NMR_HOLDOUT_MAIN_HEAVY: list[dict[str, Any]] = [
    {
        "molecule": "PH3",
        "cluster": "nmr_ho_PH3",
        "atoms": [("P", 0.0, 0.0, 0.0), ("H", 1.190, 0.0, -0.774), ("H", -0.595, 1.0306, -0.774), ("H", -0.595, -1.0306, -0.774)],
        "nuclei": [(0, "31P", 594.45, "gas_exp_abs_shielding_Jameson"), (1, "1H", 29.55, "gas_exp_abs_shielding")],
    },
    {
        "molecule": "H2S",
        "cluster": "nmr_ho_H2S",
        "atoms": [("S", 0.0, 0.0, 0.0), ("H", 0.0, 0.962, -0.927), ("H", 0.0, -0.962, -0.927)],
        "nuclei": [(0, "33S", 752.0, "semi_exp_eq_shielding_Teale2013"), (1, "1H", 30.90, "gas_exp_abs_shielding")],
    },
    {
        "molecule": "SiH4",
        "cluster": "nmr_ho_SiH4",
        "atoms": [("Si", 0.0, 0.0, 0.0), ("H", 0.854, 0.854, 0.854), ("H", -0.854, -0.854, 0.854), ("H", -0.854, 0.854, -0.854), ("H", 0.854, -0.854, -0.854)],
        "nuclei": [(0, "29Si", 475.3, "gas_exp_abs_shielding"), (1, "1H", 28.05, "gas_exp_abs_shielding")],
    },
    {
        "molecule": "OCS",
        "cluster": "nmr_ho_OCS",
        "atoms": [("O", 0.0, 0.0, -1.156), ("C", 0.0, 0.0, 0.0), ("S", 0.0, 0.0, 1.561)],
        "nuclei": [(0, "17O", 107.9, "Teale2013_CCSDT"), (1, "13C", 30.0, "Teale2013_CCSDT"), (2, "33S", 843.0, "Teale2013_CCSDT")],
    },
    {
        "molecule": "CF4",
        "cluster": "nmr_ho_CF4",
        "atoms": [("C", 0.0, 0.0, 0.0), ("F", 0.7615, 0.7615, 0.7615), ("F", -0.7615, -0.7615, 0.7615), ("F", -0.7615, 0.7615, -0.7615), ("F", 0.7615, -0.7615, -0.7615)],
        "nuclei": [(0, "13C", 64.5, "gas_exp_abs_shielding"), (1, "19F", 259.0, "gas_exp_abs_shielding")],
    },
    {
        "molecule": "BF3",
        "cluster": "nmr_ho_BF3",
        "atoms": [("B", 0.0, 0.0, 0.0), ("F", 1.307, 0.0, 0.0), ("F", -0.6535, 1.1319, 0.0), ("F", -0.6535, -1.1319, 0.0)],
        "nuclei": [(0, "11B", 98.2, "gas_exp_abs_shielding"), (1, "19F", 327.2, "gas_exp_abs_shielding")],
    },
    {
        "molecule": "HCl",
        "cluster": "nmr_ho_HCl",
        "atoms": [("Cl", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, 1.2746)],
        "nuclei": [(0, "35Cl", 952.0, "semi_exp_eq_shielding"), (1, "1H", 31.06, "gas_exp_abs_shielding")],
    },
    {
        "molecule": "CH3CN",
        "cluster": "nmr_ho_CH3CN",
        "atoms": [
            ("C", 0.0, 0.0, -1.180), ("C", 0.0, 0.0, 0.278), ("N", 0.0, 0.0, 1.435),
            ("H", 1.028, 0.0, -1.555), ("H", -0.514, 0.8903, -1.555), ("H", -0.514, -0.8903, -1.555),
        ],
        "nuclei": [(0, "13C_me", 187.7, "gas_exp_abs_shielding"), (1, "13C_cn", 73.8, "gas_exp_abs_shielding"), (2, "15N", -8.1, "gas_exp_abs_shielding"), (3, "1H", 30.15, "gas_exp_abs_shielding")],
    },
]

NMR_HOLDOUT_TM: list[dict[str, Any]] = [
    {
        "molecule": "Cr(CO)6",
        "cluster": "nmr_ho_tm_CrCO6",
        "atom_str": _octahedral_co("Cr", 1.914, 1.141),
        "nuclei": [(0, "53Cr", None, "raw_isotropic_tensor_and_CO_shieldings"), (1, "13C", None, "CO_carbon"), (2, "17O", None, "CO_oxygen")],
    },
    {
        "molecule": "VOCl3",
        "cluster": "nmr_ho_tm_VOCl3",
        "atom_str": (
            "V 0.0 0.0 0.0\n"
            "O 0.0 0.0 1.570\n"
            "Cl 2.020 0.0 -0.715\n"
            "Cl -1.010 1.7494 -0.715\n"
            "Cl -1.010 -1.7494 -0.715"
        ),
        "nuclei": [(0, "51V", None, "standard_51V_NMR_reference_raw_tensor"), (1, "17O", None, "oxo_oxygen")],
    },
]


# ---------------------------------------------------------------------------
# Strict Disjointness Verification
# ---------------------------------------------------------------------------
def load_holdout_gmtkn55_reactions(gmtkn_root: str | Path, subset_key: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Load a strictly disjoint GMTKN55 holdout slice and assert zero overlap with dev panels."""
    spec = HOLDOUT_GMTKN55_SPECS[subset_key]
    raw_sub = spec["raw_subset"]
    if raw_sub in DEV_GMTKN55_FULL_SUBSETS:
        raise ValueError(f"Holdout subset {subset_key} overlaps dev subset {raw_sub}!")

    rxns_all, _ = load_gmtkn55_subset_defs(gmtkn_root, raw_sub, w4_canary=False)
    sl = spec["slice"]
    if sl == "all":
        rxns = rxns_all
    elif sl == "s66_hb":
        rxns = [r for r in rxns_all if 1 <= r["index"] <= 23]
    elif sl == "s66_mix":
        rxns = [r for r in rxns_all if 47 <= r["index"] <= 66]
    elif sl == "w4_complement":
        rxns = [r for r in rxns_all if not all(s.lower() in W4_CANARY_SPECIES for s in r["species"])]
    else:
        raise ValueError(f"Unknown slice {sl!r}")

    # Hard programmatic disjointness assertions
    if raw_sub == "S66":
        for r in rxns:
            assert r["index"] not in DEV_S66_INDICES, f"S66 index {r['index']} leaks into dev S66-disp!"
    if raw_sub == "W4-11":
        for r in rxns:
            assert not all(s.lower() in W4_CANARY_SPECIES for s in r["species"]), f"W4-11 rxn {r['label']} leaks into dev W4-11*!"

    for r in rxns:
        r["subset_key"] = subset_key
        r["family"] = spec["family"]
        r["basis"] = spec["basis"]
        # Use unique 1-based reaction index (RG18 has 16 duplicate .res labels and BHDIV10 has 1)
        r["cluster_id"] = f"{subset_key}:rxn_{r['index']}"
    species = sorted({sp for r in rxns for sp in r["species"]})
    return rxns, species


def verify_holdout_disjointness(gmtkn_root: str | Path | None = None) -> dict[str, Any]:
    """Programmatically verify ZERO overlap between v7.1 dev panels and v7.2 blind holdout panels."""
    violations: list[str] = []

    # 1. GMTKN55 subset / slice check
    gmtkn_summary: dict[str, Any] = {}
    for skey, spec in HOLDOUT_GMTKN55_SPECS.items():
        if skey in M8_SUBSETS:
            violations.append(f"Holdout key {skey} collides with dev M8 subset")
        if spec["raw_subset"] in DEV_GMTKN55_FULL_SUBSETS:
            violations.append(f"Holdout {skey} uses fully-seen dev subset {spec['raw_subset']}")
        if gmtkn_root and Path(gmtkn_root).is_dir():
            rxns, sps = load_holdout_gmtkn55_reactions(gmtkn_root, skey)
            gmtkn_summary[skey] = {"family": spec["family"], "basis": spec["basis"], "n_rxns": len(rxns), "n_mols": len(sps)}

    # 2. TM holdout check
    _, tm_rxns = build_tm_holdout_catalog()
    for r in tm_rxns:
        if r["complex"] in DEV_TM_COMPLEXES:
            violations.append(f"TM holdout complex {r['complex']} overlaps dev TM/Ni suite")

    # 3. NMR holdout check
    for entry in NMR_HOLDOUT_MAIN_HEAVY + NMR_HOLDOUT_TM:
        if entry["molecule"] in DEV_NMR_MOLECULES:
            violations.append(f"NMR holdout molecule {entry['molecule']} overlaps dev Main-16/Aromatics")

    return {
        "strictly_disjoint": len(violations) == 0,
        "violations": violations,
        "n_gmtkn55_holdout_subsets": len(HOLDOUT_GMTKN55_SPECS),
        "gmtkn55_holdout_summary": gmtkn_summary,
        "n_tm_holdout_reactions": len(tm_rxns),
        "n_nmr_holdout_main_molecules": len(NMR_HOLDOUT_MAIN_HEAVY),
        "n_nmr_holdout_tm_molecules": len(NMR_HOLDOUT_TM),
    }


# ---------------------------------------------------------------------------
# Paired Cluster Bootstrap Statistical Scorer (Deterministic)
# ---------------------------------------------------------------------------
def paired_cluster_bootstrap(
    records: list[dict[str, Any]],
    *,
    n_boot: int = 10000,
    seed: int = 20261215,
    alpha: float = 0.05,
    small_panel_threshold: int = 15,
) -> dict[str, Any]:
    """Run deterministic paired cluster bootstrap comparing candidate vs control signed errors.

    Each element of ``records`` must contain:
      - ``id``: unique item identifier (reaction/nucleus)
      - ``cluster``: independent grouping unit (reaction family, ligand scaffold, molecule, solid family)
      - ``err_control``: signed error (pred - ref) of control functional
      - ``err_candidate``: signed error (pred - ref) of candidate functional
      - optional ``converged_control`` / ``converged_candidate`` (default True; any False excluded & reported)

    Returns paired point estimates (``delta_mae = MAE_cand - MAE_ctrl``; negative is better),
    cluster-bootstrap (1 - alpha) confidence intervals, one-sided p-value ``P(delta_mae >= 0)``,
    cluster win rates, and raw per-item signed errors for small panels.
    """
    valid: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for rec in records:
        c_ok = bool(rec.get("converged_control", True))
        k_ok = bool(rec.get("converged_candidate", True))
        ec = rec.get("err_control")
        ek = rec.get("err_candidate")
        fin = (
            isinstance(ec, (int, float)) and math.isfinite(ec)
            and isinstance(ek, (int, float)) and math.isfinite(ek)
        )
        if not (c_ok and k_ok and fin):
            excluded.append({
                "id": rec.get("id"),
                "cluster": rec.get("cluster"),
                "converged_control": c_ok,
                "converged_candidate": k_ok,
            })
            continue
        valid.append({
            "id": str(rec["id"]),
            "cluster": str(rec["cluster"]),
            "err_control": float(ec),
            "err_candidate": float(ek),
        })

    if not valid:
        return {
            "n_items": 0,
            "n_clusters": 0,
            "n_excluded": len(excluded),
            "excluded": excluded,
            "error": "no valid paired converged items",
        }

    # Group by cluster
    by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in valid:
        by_cluster[item["cluster"]].append(item)
    cluster_names = sorted(by_cluster.keys())
    n_clusters = len(cluster_names)

    # Precompute cluster-level sufficient statistics for ultra-fast vectorized bootstrap!
    c_sizes = np.array([len(by_cluster[c]) for c in cluster_names], dtype=np.float64)
    c_abs_ctrl = np.array([sum(abs(x["err_control"]) for x in by_cluster[c]) for c in cluster_names], dtype=np.float64)
    c_abs_cand = np.array([sum(abs(x["err_candidate"]) for x in by_cluster[c]) for c in cluster_names], dtype=np.float64)
    c_sq_ctrl = np.array([sum(x["err_control"] ** 2 for x in by_cluster[c]) for c in cluster_names], dtype=np.float64)
    c_sq_cand = np.array([sum(x["err_candidate"] ** 2 for x in by_cluster[c]) for c in cluster_names], dtype=np.float64)
    c_sum_ctrl = np.array([sum(x["err_control"] for x in by_cluster[c]) for c in cluster_names], dtype=np.float64)
    c_sum_cand = np.array([sum(x["err_candidate"] for x in by_cluster[c]) for c in cluster_names], dtype=np.float64)

    n_items = int(np.sum(c_sizes))
    mae_ctrl = float(np.sum(c_abs_ctrl) / n_items)
    mae_cand = float(np.sum(c_abs_cand) / n_items)
    rmse_ctrl = float(math.sqrt(np.sum(c_sq_ctrl) / n_items))
    rmse_cand = float(math.sqrt(np.sum(c_sq_cand) / n_items))
    mse_ctrl = float(np.sum(c_sum_ctrl) / n_items)
    mse_cand = float(np.sum(c_sum_cand) / n_items)
    delta_mae = mae_cand - mae_ctrl
    delta_rmse = rmse_cand - rmse_ctrl

    # Cluster-level MAE improvements
    c_mae_diff = (c_abs_cand - c_abs_ctrl) / c_sizes
    n_clusters_improved = int(np.sum(c_mae_diff < -1e-12))
    n_clusters_worsened = int(np.sum(c_mae_diff > 1e-12))
    n_clusters_tied = n_clusters - n_clusters_improved - n_clusters_worsened

    # Deterministic paired cluster bootstrap
    rng = np.random.default_rng(int(seed))
    boot_delta_mae = np.empty(int(n_boot), dtype=np.float64)
    boot_delta_rmse = np.empty(int(n_boot), dtype=np.float64)

    # Chunk draws so memory stays bounded even for large n_clusters * n_boot
    chunk = 2000
    for start in range(0, int(n_boot), chunk):
        m = min(chunk, int(n_boot) - start)
        idx = rng.integers(0, n_clusters, size=(m, n_clusters))
        w_n = c_sizes[idx].sum(axis=1)
        b_mae_ctrl = c_abs_ctrl[idx].sum(axis=1) / w_n
        b_mae_cand = c_abs_cand[idx].sum(axis=1) / w_n
        b_rmse_ctrl = np.sqrt(c_sq_ctrl[idx].sum(axis=1) / w_n)
        b_rmse_cand = np.sqrt(c_sq_cand[idx].sum(axis=1) / w_n)
        boot_delta_mae[start : start + m] = b_mae_cand - b_mae_ctrl
        boot_delta_rmse[start : start + m] = b_rmse_cand - b_rmse_ctrl

    q_lo, q_hi = 100.0 * (0.5 * alpha), 100.0 * (1.0 - 0.5 * alpha)
    ci_mae = [float(np.percentile(boot_delta_mae, q_lo)), float(np.percentile(boot_delta_mae, q_hi))]
    ci_rmse = [float(np.percentile(boot_delta_rmse, q_lo)), float(np.percentile(boot_delta_rmse, q_hi))]
    p_non_improve = float(np.mean(boot_delta_mae >= 0.0))

    out: dict[str, Any] = {
        "n_items": n_items,
        "n_clusters": n_clusters,
        "n_excluded": len(excluded),
        "excluded": excluded,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "alpha": float(alpha),
        "mae_control": round(mae_ctrl, 5),
        "mae_candidate": round(mae_cand, 5),
        "delta_mae": round(delta_mae, 5),
        "delta_mae_ci95": [round(ci_mae[0], 5), round(ci_mae[1], 5)],
        "delta_mae_boot_se": round(float(np.std(boot_delta_mae, ddof=1)), 5),
        "p_value_candidate_not_better": round(p_non_improve, 5),
        "significant_improvement_ci95": bool(ci_mae[1] < 0.0),
        "significant_regression_ci95": bool(ci_mae[0] > 0.0),
        "rmse_control": round(rmse_ctrl, 5),
        "rmse_candidate": round(rmse_cand, 5),
        "delta_rmse": round(delta_rmse, 5),
        "delta_rmse_ci95": [round(ci_rmse[0], 5), round(ci_rmse[1], 5)],
        "mse_control": round(mse_ctrl, 5),
        "mse_candidate": round(mse_cand, 5),
        "clusters_improved": n_clusters_improved,
        "clusters_worsened": n_clusters_worsened,
        "clusters_tied": n_clusters_tied,
    }
    # Always publish raw signed errors for tiny panels (PLAN.md §6)
    if n_items < small_panel_threshold or n_clusters < 8:
        out["raw_signed_errors"] = [
            {
                "id": it["id"],
                "cluster": it["cluster"],
                "err_control": round(it["err_control"], 4),
                "err_candidate": round(it["err_candidate"], 4),
                "delta_abs_err": round(abs(it["err_candidate"]) - abs(it["err_control"]), 4),
            }
            for it in valid
        ]
    return out


def evaluate_milestone6_scorecard(
    dev_panels: dict[str, list[dict[str, Any]]],
    holdout_panels: dict[str, list[dict[str, Any]]],
    *,
    control_name: str = "v7.1",
    candidate_name: str = "v72_candidate",
    n_boot: int = 10000,
    seed: int = 20261215,
) -> dict[str, Any]:
    """Produce the Milestone 6 scorecard keeping dev and blind holdout strictly separated."""
    # Assert no panel name or item ID leaks between dev and holdout
    dev_ids = {str(r["id"]) for recs in dev_panels.values() for r in recs}
    ho_ids = {str(r["id"]) for recs in holdout_panels.values() for r in recs}
    overlap = sorted(dev_ids & ho_ids)
    if overlap:
        raise ValueError(f"Dev/holdout contamination detected on item IDs: {overlap[:10]}")

    dev_scored = {
        name: paired_cluster_bootstrap(recs, n_boot=n_boot, seed=seed)
        for name, recs in sorted(dev_panels.items())
    }
    ho_scored = {
        name: paired_cluster_bootstrap(recs, n_boot=n_boot, seed=seed)
        for name, recs in sorted(holdout_panels.items())
    }

    any_excluded = any(v.get("n_excluded", 0) > 0 for v in list(dev_scored.values()) + list(ho_scored.values()))
    ho_improved = [k for k, v in ho_scored.items() if v.get("significant_improvement_ci95")]
    ho_regressed = [k for k, v in ho_scored.items() if v.get("significant_regression_ci95")]

    return {
        "control": control_name,
        "candidate": candidate_name,
        "strict_dev_holdout_separation": True,
        "unreported_or_excluded_failures": any_excluded,
        "development_panels_already_seen": dev_scored,
        "blind_holdout_panels": ho_scored,
        "holdout_decision_summary": {
            "n_holdout_panels": len(ho_scored),
            "panels_significantly_improved_95ci": ho_improved,
            "panels_significantly_regressed_95ci": ho_regressed,
            "clean_pass_candidate": (len(ho_improved) > 0) and (len(ho_regressed) == 0) and (not any_excluded),
        },
    }


# ---------------------------------------------------------------------------
# Runner for Blind Holdout Energy Execution (ready for frozen v7.2 candidates!)
# ---------------------------------------------------------------------------
def _load_converged_cache(out_jsonl: Path) -> dict[str, dict[str, Any]]:
    """Load already-converged species records from an append-only holdout JSONL (order-independent)."""
    cache: dict[str, dict[str, Any]] = {}
    if not out_jsonl.is_file():
        return cache
    for line in out_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = row.get("key")
        rec = row.get("rec", {})
        if not key or not rec.get("converged"):
            continue
        cur = cache.get(key)
        # Prefer lower variational e_scf if duplicate converged attempts exist
        if cur is None or float(rec.get("e_scf", float("inf"))) < float(cur.get("e_scf", float("inf"))):
            cache[key] = rec
    return cache


def _build_tenxc_for_preset(mol, pname: str, cfg: dict[str, Any], *, common: dict[str, Any]):
    """Construct a TenXCV7 instance for a named preset or explicit config (fail-closed)."""
    from loupdft.tenxc_v7 import TenXCV7

    kw = dict(common)
    if cfg:
        kw.update(cfg)
    if pname == "v7_0":
        return TenXCV7.v7_0(mol, **kw)
    if pname == "v7_1":
        return TenXCV7.v7_1(mol, **kw)
    if pname == "v7_1_tm":
        return TenXCV7.v7_1_tm(mol, **kw)
    if pname == "v7_2":
        return TenXCV7.v7_2(mol, **kw)
    if pname == "v7_2_tm":
        return TenXCV7.v7_2_tm(mol, **kw)
    if pname == "v8":
        if not hasattr(TenXCV7, "v8"):
            raise ValueError("Preset 'v8' requested but TenXCV7.v8() is not yet defined on this branch")
        return TenXCV7.v8(mol, **kw)
    if not cfg:
        raise ValueError(
            f"Unknown preset {pname!r} with empty config dict; pass an explicit --candidate-json "
            "or use one of ('v7_0', 'v7_1', 'v7_1_tm', 'v7_2', 'v7_2_tm', 'v8')"
        )
    return TenXCV7(mol, **kw)


def run_holdout_gmtkn55_subset(
    gmtkn_root: str | Path,
    subset_key: str,
    preset_specs: list[tuple[str, dict[str, Any]]],
    *,
    out_jsonl: Path,
    resume: bool = True,
    check_gpu_preflight: bool = True,
) -> dict[str, Any]:
    """Execute one strictly disjoint GMTKN55 holdout subset for controls + frozen candidates."""
    from pyscf import gto
    from loupdft._lib import release_cached_devices

    if check_gpu_preflight:
        preflight_gpu_check()

    spec = HOLDOUT_GMTKN55_SPECS[subset_key]
    raw_sub = spec["raw_subset"]
    bas = spec["basis"]
    rxns, species = load_holdout_gmtkn55_reactions(gmtkn_root, subset_key)
    cached = _load_converged_cache(out_jsonl) if resume else {}

    n_ran = 0
    n_cached = 0
    for sp in species:
        mdir = Path(gmtkn_root) / raw_sub / sp
        xyz_lines = (mdir / "struc.xyz").read_text(encoding="utf-8").splitlines()
        nat = int(xyz_lines[0].strip())
        atom_str = "\n".join(xyz_lines[2 : 2 + nat])
        chrg = int((mdir / ".CHRG").read_text().strip()) if (mdir / ".CHRG").is_file() else 0
        uhf = int((mdir / ".UHF").read_text().strip()) if (mdir / ".UHF").is_file() else 0
        mol = None

        for pname, cfg in preset_specs:
            key = f"{pname}|HOLDOUT_{subset_key}|{bas}|{sp}"
            if resume and key in cached:
                n_cached += 1
                continue
            if mol is None:
                mol = gto.M(atom=atom_str, basis=bas, charge=chrg, spin=uhf, unit="Angstrom", max_memory=48000, verbose=0)
            t0 = time.perf_counter()
            # Force exact RI (use_thc=False) for all reaction energies (PLAN_TENXC_V8 §2 Neg Result #4)
            common = dict(
                grid_level=3, dyson_grid_level=1, nomega=16, frozen_core=True,
                lr_compress=1e-6, conv_tol=1e-8, conv_tol_grad=1e-5, max_cycle=120, ozaki_slices=-1,
                use_thc=False,
            )
            stage = "unshifted"
            with _build_tenxc_for_preset(mol, pname, cfg, common=common) as tx:
                res = tx.kernel()
                dm_last = tx.make_rdm1()
                s2 = compute_s2(mol, res.mo_coeff, bool(tx.unrestricted))
                used_thc = bool(tx.used_thc)
                corr_backend = str(getattr(tx, "corr_backend", ""))
            release_cached_devices()
            # Deterministic level-shift anneal + unshifted FP64 polish if unshifted SCF stalled
            if not res.converged:
                stage = "anneal_0.30_polish_0.0"
                common_ls = dict(common, level_shift=0.30, max_cycle=140)
                with _build_tenxc_for_preset(mol, pname, cfg, common=common_ls) as tx_ls:
                    res_ls = tx_ls.kernel(dm0=dm_last)
                    dm_ls = tx_ls.make_rdm1()
                release_cached_devices()
                if res_ls.converged:
                    common_pol = dict(common, level_shift=0.0, coarse_grid_level=None, single_switch=None)
                    with _build_tenxc_for_preset(mol, pname, cfg, common=common_pol) as tx_p:
                        res = tx_p.kernel(dm0=dm_ls)
                        s2 = compute_s2(mol, res.mo_coeff, bool(tx_p.unrestricted))
                        used_thc = bool(tx_p.used_thc)
                        corr_backend = str(getattr(tx_p, "corr_backend", ""))
                    release_cached_devices()
                else:
                    stage = "anneal_0.30_failed"
            rec = {
                "e_tot": float(res.e_tot),
                "e_scf": float(res.e_scf),
                "e_xc_sr": float(res.e_xc_sr),
                "e_c_dyson": float(res.e_c_dyson),
                "e_c_mr_os": float(res.e_c_mr_os),
                "x_min": float(res.x_min),
                "converged": bool(res.converged),
                "n_iter": int(res.n_iter),
                "stage": stage,
                "s2": round(s2, 5),
                "used_thc": used_thc,
                "corr_backend": corr_backend,
                "nao": int(mol.nao),
                "wall_s": round(time.perf_counter() - t0, 3),
            }
            gc.collect()
            n_ran += 1
            append_jsonl_record(
                out_jsonl,
                {
                    "key": key,
                    "preset": pname,
                    "subset": subset_key,
                    "basis": bas,
                    "species": sp,
                    "timestamps": now_timestamps(),
                    "rec": rec,
                },
            )

    return {"subset_key": subset_key, "n_rxns": len(rxns), "n_species": len(species), "n_ran": n_ran, "n_cached": n_cached}


def run_holdout_nmr_suite(
    preset_specs: list[tuple[str, dict[str, Any]]],
    *,
    out_jsonl: Path,
    include_tm: bool = False,
    resume: bool = True,
    check_gpu_preflight: bool = True,
) -> dict[str, Any]:
    """Execute the strictly disjoint heavy-heteroatom (and optional TM) GIAO NMR holdout in pcSseg-2."""
    from pyscf import gto
    from loupdft._lib import release_cached_devices

    if check_gpu_preflight:
        preflight_gpu_check()

    cached = _load_converged_cache(out_jsonl) if resume else {}
    entries = list(NMR_HOLDOUT_MAIN_HEAVY) + (list(NMR_HOLDOUT_TM) if include_tm else [])
    n_ran = 0
    n_cached = 0
    for entry in entries:
        mname = entry["molecule"]
        atom_spec = entry["atom_str"] if "atom_str" in entry else [(el, (x, y, z)) for el, x, y, z in entry["atoms"]]
        mol = None
        for pname, cfg in preset_specs:
            key = f"{pname}|HOLDOUT_NMR|pcSseg-2|{mname}"
            if resume and key in cached:
                n_cached += 1
                continue
            if mol is None:
                mol = gto.M(atom=atom_spec, basis="pcSseg-2", unit="Angstrom", max_memory=48000, verbose=0)
            t0 = time.perf_counter()
            common = dict(
                grid_level=3, dyson_grid_level=1, nomega=16, frozen_core=True,
                lr_compress=1e-6, conv_tol=1e-8, conv_tol_grad=1e-5, max_cycle=120, ozaki_slices=-1,
                use_thc=False, for_response=True,
            )
            from loupdft.tenxc_v7_nmr import giao_shielding

            with _build_tenxc_for_preset(mol, pname, cfg, common=common) as tx:
                res = tx.kernel()
                sig = giao_shielding(tx, ralda_mode=2)
                iso = [float(x) for x in (np.einsum("aii->a", np.asarray(sig, dtype=float)) / 3.0).ravel()]
                rec = {
                    "converged": bool(res.converged),
                    "e_tot": float(res.e_tot),
                    "e_scf": float(res.e_scf),
                    "used_thc": bool(tx.used_thc),
                    "isotropic_ppm": iso,
                    "nao": int(mol.nao),
                    "wall_s": round(time.perf_counter() - t0, 3),
                }
            gc.collect()
            release_cached_devices()
            n_ran += 1
            append_jsonl_record(
                out_jsonl,
                {
                    "key": key,
                    "preset": pname,
                    "subset": "HOLDOUT_NMR",
                    "molecule": mname,
                    "cluster": entry["cluster"],
                    "timestamps": now_timestamps(),
                    "rec": rec,
                },
            )
    return {"n_molecules": len(entries), "n_ran": n_ran, "n_cached": n_cached}


def score_holdout_gmtkn55_jsonl(
    gmtkn_root: str | Path,
    jsonl_path: Path,
    subset_keys: list[str],
    *,
    control_preset: str = "v7_1",
    candidate_preset: str = "v7_1_tm",
    n_boot: int = 10000,
    seed: int = 20261215,
) -> dict[str, Any]:
    """Score strictly disjoint GMTKN55 holdout subsets from JSONL with paired cluster bootstrap."""
    # Retain all attempts, pick lowest e_scf among converged attempts (never accept unconverged)
    converged_map = _load_converged_cache(jsonl_path)
    panels: dict[str, list[dict[str, Any]]] = {}
    for skey in subset_keys:
        spec = HOLDOUT_GMTKN55_SPECS[skey]
        bas = spec["basis"]
        rxns, _ = load_holdout_gmtkn55_reactions(gmtkn_root, skey)
        rows: list[dict[str, Any]] = []
        for rx in rxns:
            def _eval_rx(pname: str):
                total = 0.0
                for sp, coef in zip(rx["species"], rx["coefs"]):
                    rec = converged_map.get(f"{pname}|HOLDOUT_{skey}|{bas}|{sp}")
                    if rec is None or not rec.get("converged"):
                        return None, False
                    total += float(coef) * float(rec["e_tot"])
                return total * KCAL_PER_HA, True

            val_c, ok_c = _eval_rx(control_preset)
            val_k, ok_k = _eval_rx(candidate_preset)
            ref = float(rx["ref_kcal"])
            rows.append({
                "id": f"HO_{skey}:rxn_{rx['index']}",
                "cluster": rx["cluster_id"],
                "err_control": (val_c - ref) if ok_c else None,
                "err_candidate": (val_k - ref) if ok_k else None,
                "converged_control": ok_c,
                "converged_candidate": ok_k,
            })
        panels[skey] = rows

    scored = {
        skey: paired_cluster_bootstrap(rows, n_boot=n_boot, seed=seed)
        for skey, rows in sorted(panels.items())
    }
    return {
        "control": control_preset,
        "candidate": candidate_preset,
        "subsets": scored,
    }


def score_holdout_nmr_jsonl(
    jsonl_path: Path,
    *,
    control_preset: str = "v7_1",
    candidate_preset: str = "v7_1_tm",
    n_boot: int = 10000,
    seed: int = 20261215,
) -> dict[str, Any]:
    """Score strictly disjoint heavy-heteroatom NMR holdout (pcSseg-2) grouped by molecule."""
    converged_map = _load_converged_cache(jsonl_path)
    heavy_rows: list[dict[str, Any]] = []
    proton_rows: list[dict[str, Any]] = []
    for entry in NMR_HOLDOUT_MAIN_HEAVY:
        mname = entry["molecule"]
        rc = converged_map.get(f"{control_preset}|HOLDOUT_NMR|pcSseg-2|{mname}")
        rk = converged_map.get(f"{candidate_preset}|HOLDOUT_NMR|pcSseg-2|{mname}")
        for atm_idx, nuc_lbl, ref_ppm, _ in entry["nuclei"]:
            if ref_ppm is None:
                continue
            ok_c = bool(rc and rc.get("converged") and atm_idx < len(rc.get("isotropic_ppm", [])))
            ok_k = bool(rk and rk.get("converged") and atm_idx < len(rk.get("isotropic_ppm", [])))
            row = {
                "id": f"HO_NMR:{mname}:{nuc_lbl}",
                "cluster": entry["cluster"],
                "err_control": (float(rc["isotropic_ppm"][atm_idx]) - float(ref_ppm)) if ok_c else None,
                "err_candidate": (float(rk["isotropic_ppm"][atm_idx]) - float(ref_ppm)) if ok_k else None,
                "converged_control": ok_c,
                "converged_candidate": ok_k,
            }
            if nuc_lbl == "1H":
                proton_rows.append(row)
            else:
                heavy_rows.append(row)
    return {
        "control": control_preset,
        "candidate": candidate_preset,
        "heavy_nuclei": paired_cluster_bootstrap(heavy_rows, n_boot=n_boot, seed=seed),
        "proton_1H": paired_cluster_bootstrap(proton_rows, n_boot=n_boot, seed=seed),
    }


def run_holdout_tm_suite(
    preset_specs: list[tuple[str, dict[str, Any]]],
    *,
    out_jsonl: Path,
    seed_bank_dir: Path | None = None,
    seed_set: str = "compact",
    resume: bool = True,
    check_gpu_preflight: bool = True,
) -> dict[str, Any]:
    """Execute the 5 strictly disjoint 3d-TM holdout reactions using the multi-seed spin protocol."""
    from pyscf import gto
    from v72_spin_protocol import _load_existing_seed_records, run_protocol_for_system

    if check_gpu_preflight:
        preflight_gpu_check()

    mols, rxns = build_tm_holdout_catalog()
    resume_cache = _load_existing_seed_records([out_jsonl]) if resume else None
    summaries: dict[str, Any] = {}
    for sp_name, (atom_str, chg, spn) in mols.items():
        mol = gto.M(atom=atom_str, basis="def2-tzvp", charge=chg, spin=spn, unit="Angstrom", max_memory=48000, verbose=0)
        summaries[sp_name] = run_protocol_for_system(
            mol,
            suite="HOLDOUT_TM",
            species=sp_name,
            presets=preset_specs,
            seed_set=seed_set,
            out_jsonl=out_jsonl,
            check_gpu_preflight=False,
            seed_bank_dir=seed_bank_dir,
            resume_cache=resume_cache,
        )
    return {"n_species": len(mols), "n_rxns": len(rxns), "species_done": sorted(summaries.keys())}


def score_holdout_tm_jsonl(
    jsonl_path: Path,
    *,
    control_preset: str = "v7_1",
    candidate_preset: str = "v7_1_tm",
    n_boot: int = 10000,
    seed: int = 20261215,
) -> dict[str, Any]:
    """Score the 5 strictly disjoint 3d-TM holdout reactions from JSONL (variational lowest e_scf)."""
    converged_map = _load_converged_cache(jsonl_path)
    _, rxns = build_tm_holdout_catalog()
    rows: list[dict[str, Any]] = []
    for rx in rxns:
        def _eval_rx(pname: str):
            total = 0.0
            for sp_name, coef in rx["stoich"]:
                rec = converged_map.get(f"{pname}|HOLDOUT_TM|def2-tzvp|{sp_name}")
                if rec is None or not rec.get("converged"):
                    return None, False
                total += float(coef) * float(rec["e_tot"])
            return total * KCAL_PER_HA, True

        vc, okc = _eval_rx(control_preset)
        vk, okk = _eval_rx(candidate_preset)
        ref = float(rx["ref_kcal"])
        rows.append({
            "id": rx["id"],
            "cluster": rx["cluster"],
            "err_control": (vc - ref) if okc else None,
            "err_candidate": (vk - ref) if okk else None,
            "converged_control": okc,
            "converged_candidate": okk,
        })
    return {
        "control": control_preset,
        "candidate": candidate_preset,
        "tm_holdout": paired_cluster_bootstrap(rows, n_boot=n_boot, seed=seed),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="TenXC v7.2 Strictly Disjoint Holdout Suite & Bootstrap Scorer")
    ap.add_argument("--verify-only", action="store_true", help="Audit holdout definitions and disjointness without running GPU jobs")
    ap.add_argument("--gmtkn-root", default="/mnt/homes/zwingel/loupdft/gmtkn55")
    ap.add_argument("--run-subsets", default="", help="Comma-separated holdout GMTKN55 subset keys to execute")
    ap.add_argument("--run-tm", action="store_true", help="Run strictly disjoint 5-reaction 3d-TM holdout via multi-seed spin protocol")
    ap.add_argument("--run-nmr", action="store_true", help="Run strictly disjoint heavy-heteroatom NMR holdout (pcSseg-2)")
    ap.add_argument("--include-tm-nmr", action="store_true", help="Include Cr(CO)6 / VOCl3 TM NMR holdout")
    ap.add_argument("--presets", default="v7_0,v7_1,v7_1_tm", help="Comma-separated preset names")
    ap.add_argument("--candidate-json", default="", help="Optional JSON file mapping custom candidate_name -> TenXCV7 kwargs")
    ap.add_argument("--seed-bank-dir", default="", help="Optional seed bank dir for --run-tm")
    ap.add_argument("--out-jsonl", default="")
    ap.add_argument("--score-control", default="v7_1")
    ap.add_argument("--score-candidate", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--no-preflight", action="store_true")
    args = ap.parse_args(argv)

    preset_specs: list[tuple[str, dict[str, Any]]] = [(p.strip(), {}) for p in args.presets.split(",") if p.strip()]
    if args.candidate_json:
        cand_map = json.loads(Path(args.candidate_json).read_text(encoding="utf-8"))
        for cname, cfg in cand_map.items():
            preset_specs.append((str(cname), dict(cfg)))

    report: dict[str, Any] = {
        "timestamps": now_timestamps(),
        "disjointness_audit": verify_holdout_disjointness(args.gmtkn_root if Path(args.gmtkn_root).is_dir() else None),
        "environment": collect_environment_metadata(),
    }

    if not args.verify_only:
        out_jsonl = Path(args.out_jsonl) if args.out_jsonl else Path("holdout_results.jsonl")
        if args.run_subsets:
            skeys = [s.strip() for s in args.run_subsets.split(",") if s.strip()]
            run_summ = []
            for idx, skey in enumerate(skeys):
                run_summ.append(
                    run_holdout_gmtkn55_subset(
                        args.gmtkn_root,
                        skey,
                        preset_specs,
                        out_jsonl=out_jsonl,
                        resume=(not args.no_resume),
                        check_gpu_preflight=(not args.no_preflight and idx == 0),
                    )
                )
            report["gmtkn55_runs"] = run_summ
            if args.score_candidate:
                report["paired_bootstrap_score"] = score_holdout_gmtkn55_jsonl(
                    args.gmtkn_root,
                    out_jsonl,
                    skeys,
                    control_preset=args.score_control,
                    candidate_preset=args.score_candidate,
                )
        if args.run_tm:
            report["tm_holdout_run"] = run_holdout_tm_suite(
                preset_specs,
                out_jsonl=out_jsonl,
                seed_bank_dir=(Path(args.seed_bank_dir) if args.seed_bank_dir else None),
                resume=(not args.no_resume),
                check_gpu_preflight=(not args.no_preflight and not args.run_subsets),
            )
            if args.score_candidate:
                report["paired_bootstrap_tm_score"] = score_holdout_tm_jsonl(
                    out_jsonl,
                    control_preset=args.score_control,
                    candidate_preset=args.score_candidate,
                )
        if args.run_nmr:
            report["nmr_holdout_run"] = run_holdout_nmr_suite(
                preset_specs,
                out_jsonl=out_jsonl,
                include_tm=args.include_tm_nmr,
                resume=(not args.no_resume),
                check_gpu_preflight=(not args.no_preflight and not args.run_subsets and not args.run_tm),
            )
            if args.score_candidate:
                report["paired_bootstrap_nmr_score"] = score_holdout_nmr_jsonl(
                    out_jsonl,
                    control_preset=args.score_control,
                    candidate_preset=args.score_candidate,
                )

    txt = json.dumps(report, indent=2)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(txt + "\n", encoding="utf-8")
        print(f"Wrote holdout report to {args.out_json}")
    else:
        print(txt)
    return 0 if report["disjointness_audit"]["strictly_disjoint"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
