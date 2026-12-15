#!/usr/bin/env python3
"""Milestone 0 Data Audit & Schema-Validated Manifest Generator for TenXC v7.2.

Replaces the ad-hoc shard loader in archived ``analyze_v71_sc.py`` with a strict,
order-independent manifest auditor that:
  1. Dynamically enumerates every expected energy and NMR key from authoritative
     dataset definitions (eliminating hardcoded 7-arm denominators like ``7*330``
     and ``7*23``).
  2. Verifies every scored NMR nucleus index and element symbol against both the
     molecular geometry and reference tables (``nmr_ccsdt_pcsseg2.json`` for
     Main-16 and ``TMS/NH3/H2O/CS2`` for 5-ring Aromatics).
  3. Retains ALL attempts per key with explicit ``accepted``,
     ``superseded_duplicate``, ``superseded_higher_energy``,
     ``rejected_unconverged``, ``rejected_schema``, or ``conflict_mismatch``
     metadata (never silently overwriting duplicates in filename order and never
     swallowing malformed JSON lines).
  4. Enforces ``converged=True`` on every scored energy and NMR metric.
  5. Can audit archived prototype shards in ``parquet-proto/results/``,
     archived ``v71_sc`` sweep summaries/evidence, or new TenXC v7.2 JSONL shards.

References:
  - Goerigk et al., Phys. Chem. Chem. Phys. 19, 32184 (2017) (GMTKN55).
  - Rezac, Riley & Hobza, J. Chem. Theory Comput. 7, 2427 (2011) (S66).
  - Pierloot et al., J. Chem. Theory Comput. 13, 537 (2017) (3d-TM spin states).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

KCAL_PER_HA = 627.5094740631

# Authoritative v7.1 SC sweep configuration catalog (11 configs, NOT 7!)
V71_SWEEP_CONFIGS: dict[str, dict[str, Any]] = {
    "v7.0_base":     dict(label="a25/x38/45-26/c65", a_sr=0.25, omega_x=0.38, omega_lo=0.45, omega_hi=2.60, c_mr_os=0.65, mr_mode="diff"),
    "m8_a25":        dict(label="a25/x38/52-26/c60", a_sr=0.25, omega_x=0.38, omega_lo=0.52, omega_hi=2.60, c_mr_os=0.60, mr_mode="diff"),
    "sc_a35_x40":    dict(label="a35/x40/45-26/c65", a_sr=0.35, omega_x=0.40, omega_lo=0.45, omega_hi=2.60, c_mr_os=0.65, mr_mode="diff"),
    "sc_a38_45":     dict(label="a38/x42/45-26/c65", a_sr=0.38, omega_x=0.42, omega_lo=0.45, omega_hi=2.60, c_mr_os=0.65, mr_mode="diff"),
    "sc_a40_45_h22": dict(label="a40/x42/45-22/c65", a_sr=0.40, omega_x=0.42, omega_lo=0.45, omega_hi=2.20, c_mr_os=0.65, mr_mode="diff"),
    "sc_a42_45":     dict(label="a42/x42/45-26/c65", a_sr=0.42, omega_x=0.42, omega_lo=0.45, omega_hi=2.60, c_mr_os=0.65, mr_mode="diff"),
    "sc_a42_52":     dict(label="a42/x42/52-26/c60", a_sr=0.42, omega_x=0.42, omega_lo=0.52, omega_hi=2.60, c_mr_os=0.60, mr_mode="diff"),
    "sc_a45_52":     dict(label="a45/x42/52-26/c65", a_sr=0.45, omega_x=0.42, omega_lo=0.52, omega_hi=2.60, c_mr_os=0.65, mr_mode="diff"),
    "sc_a32_x35":    dict(label="a32/x35/45-26/c65", a_sr=0.32, omega_x=0.35, omega_lo=0.45, omega_hi=2.60, c_mr_os=0.65, mr_mode="diff"),
    "sc_a35_x32":    dict(label="a35/x32/45-26/c65", a_sr=0.35, omega_x=0.32, omega_lo=0.45, omega_hi=2.60, c_mr_os=0.65, mr_mode="diff"),
    "sc_a38_x30":    dict(label="a38/x30/45-26/c65", a_sr=0.38, omega_x=0.30, omega_lo=0.45, omega_hi=2.60, c_mr_os=0.65, mr_mode="diff"),
}

M8_SUBSETS = ("G21EA", "ALKBDE10", "W4-11", "SIE4x4", "DARC", "BHPERI", "S66-disp", "ADIM6")

M8_BASIS_MAP = {
    "G21EA": "def2-tzvpd",
    "ALKBDE10": "def2-tzvp",
    "W4-11": "def2-tzvp",
    "SIE4x4": "def2-tzvp",
    "DARC": "def2-tzvp",
    "BHPERI": "def2-tzvp",
    "S66-disp": "def2-tzvp",
    "ADIM6": "def2-tzvp",
}

W4_CANARY_SPECIES = frozenset({
    "h2", "n2", "o2", "f2", "co", "co2", "h2o", "nh3", "ch4", "hf", "hcl",
    "hcn", "c2h2", "c2h4", "h2co", "h2o2", "no", "n2o", "o3", "so2", "s2",
    "cl2", "p2", "bn", "c2", "h", "c", "n", "o", "f", "p", "s", "cl", "b",
})

# Exact DF-CCSD(T)/def2-TZVP (TZ4) and composite SVP+dMP2 (ALL7 extras) Ni(II) references
NI_REFS: list[tuple[str, str, str, float, bool, str]] = [
    ("NiCl4",      "NiCl4_2m_S0",   "NiCl4_2m_S1",    -29.64, True,  "exact_TZVP_DF-CCSD(T)"),
    ("NiCN4",      "NiCN4_2m_S0",   "NiCN4_2m_S1",    +15.37, True,  "exact_TZVP_DF-CCSD(T)"),
    ("NiPH3_2Cl2", "NiPH3_2Cl2_S0", "NiPH3_2Cl2_S1",   +4.69, True,  "exact_TZVP_DF-CCSD(T)"),
    ("NiNH3_4",    "NiNH3_4_2p_S0", "NiNH3_4_2p_S1",   -2.76, True,  "exact_TZVP_DF-CCSD(T)"),
    ("Ni_gH2_v",   "Ni_gH2_S0",     "Ni_gH2_S1_vert", +45.22, False, "composite_SVP+dMP2_ROHF-UCCSD(T)"),
    ("Ni_gH2_a",   "Ni_gH2_S0",     "Ni_gH2_S1_rel",  +34.46, False, "composite_SVP+dMP2_ROHF-UCCSD(T)"),
    ("NiH2O_6",    "NiH2O_6_2p_S0", "NiH2O_6_2p_S1",  -44.50, False, "composite_SVP+dMP2_ROHF-UCCSD(T)"),
]

TM5_REFS: dict[str, float] = {
    "FeO+ (6Sigma+ - 4Delta)": -25.1,
    "[Fe(H2O)6]2+ (HS - LS)": -42.5,
    "[Fe(NH3)6]2+ (HS - LS)": -20.5,
    "[Fe(NCH)6]2+ (HS - LS)": -7.5,
    "[Fe(CO)6]2+ (HS - LS)": +49.0,
}

MR_REFS: dict[str, float] = {
    "Fe(CO)5 -> Fe(CO)4(T) + CO": +42.5,
    "[Cu2O2]2+ (bisoxo - peroxo)": +5.0,
    "[CuCl4]2- (D2d - D4h)": -7.0,
}

# Self-contained Main-16 pcSseg-2 molecule & scored nucleus catalog (25 heavy + 9 1H = 34 nuclei)
MAIN_GROUP_16: list[tuple[str, list[tuple[str, float, float, float]], list[tuple[int, str]]]] = [
    ("HF",   [("F", 0, 0, 0), ("H", 0, 0, 0.9168)], [(0, "19F"), (1, "1H")]),
    ("H2O",  [("O", 0, 0, 0), ("H", 0, 0.7570, -0.5858), ("H", 0, -0.7570, -0.5858)], [(0, "17O"), (1, "1H")]),
    ("NH3",  [("N", 0, 0, 0), ("H", 0.9377, 0, -0.3816), ("H", -0.46885, 0.81207, -0.3816), ("H", -0.46885, -0.81207, -0.3816)], [(0, "15N"), (1, "1H")]),
    ("CH4",  [("C", 0, 0, 0), ("H", 0.62758, 0.62758, 0.62758), ("H", -0.62758, -0.62758, 0.62758), ("H", -0.62758, 0.62758, -0.62758), ("H", 0.62758, -0.62758, -0.62758)], [(0, "13C"), (1, "1H")]),
    ("CO",   [("C", 0, 0, -0.56415), ("O", 0, 0, 0.56415)], [(0, "13C"), (1, "17O")]),
    ("N2",   [("N", 0, 0, -0.54885), ("N", 0, 0, 0.54885)], [(0, "15N")]),
    ("F2",   [("F", 0, 0, -0.70595), ("F", 0, 0, 0.70595)], [(0, "19F")]),
    ("HCN",  [("H", 0, 0, -1.6421), ("C", 0, 0, -0.5766), ("N", 0, 0, 0.5766)], [(1, "13C"), (2, "15N"), (0, "1H")]),
    ("C2H2", [("H", 0, 0, -1.66415), ("C", 0, 0, -0.60165), ("C", 0, 0, 0.60165), ("H", 0, 0, 1.66415)], [(1, "13C"), (0, "1H")]),
    ("H2CO", [("C", 0, 0, -0.5300), ("O", 0, 0, 0.6730), ("H", 0, 0.9346, -1.1086), ("H", 0, -0.9346, -1.1086)], [(0, "13C"), (1, "17O"), (2, "1H")]),
    ("CO2",  [("O", 0, 0, -1.1600), ("C", 0, 0, 0), ("O", 0, 0, 1.1600)], [(1, "13C"), (0, "17O")]),
    ("N2O",  [("N", 0, 0, -1.1282), ("N", 0, 0, 0), ("O", 0, 0, 1.1842)], [(0, "15N_term"), (1, "15N_cent"), (2, "17O")]),
    ("C2H4", [("C", 0, 0, -0.667), ("C", 0, 0, 0.667), ("H", 0, 0.9235, -1.2273), ("H", 0, -0.9235, -1.2273), ("H", 0, 0.9235, 1.2273), ("H", 0, -0.9235, 1.2273)], [(0, "13C"), (2, "1H")]),
    ("CH3F", [("C", 0, 0, -0.633), ("F", 0, 0, 0.750), ("H", 1.0296, 0, -0.9815), ("H", -0.5148, 0.8917, -0.9815), ("H", -0.5148, -0.8917, -0.9815)], [(0, "13C"), (1, "19F"), (2, "1H")]),
    ("PN",   [("P", 0, 0, -0.4642), ("N", 0, 0, 1.0267)], [(0, "31P"), (1, "15N")]),
    ("SO2",  [("S", 0, 0, 0.362), ("O", 0, 1.235, -0.362), ("O", 0, -1.235, -0.362)], [(0, "33S"), (1, "17O")]),
]

# Aromatics NMR site definitions (exact indices matching bench_aromatics_nmr.py)
AROMATIC_REFS_SPEC: dict[str, dict[str, Any]] = {
    "TMS": {"natm": 17, "atoms_check": {0: "Si", 1: "C", 5: "H"}, "ref_indices": {"13C": 1, "1H": 5}, "group": "arom_ref"},
    "CS2": {"natm": 3,  "atoms_check": {0: "C", 1: "S", 2: "S"},  "ref_indices": {"33S": 1},          "group": "arom_ref"},
    "NH3": {"natm": 4,  "atoms_check": {0: "N", 1: "H"},          "ref_indices": {"15N": 0},          "group": "main16"},
    "H2O": {"natm": 3,  "atoms_check": {0: "O", 1: "H", 2: "H"},  "ref_indices": {"17O": 0},          "group": "main16"},
}

AROMATICS_SPEC: list[tuple[str, int, list[tuple[int, str, str, str, float]]]] = [
    # (mol_name, natm, [(atom_idx, label, expected_el, ref_key, exp_shift_ppm), ...])
    ("benzene",   12, [(0, "13C", "C", "13C", 128.5), (6, "1H", "H", "1H", 7.24)]),
    ("pyridine",  11, [
        (0, "15N", "N", "15N", 317.3), (1, "13C_2", "C", "13C", 150.3),
        (2, "13C_3", "C", "13C", 124.0), (3, "13C_4", "C", "13C", 136.2),
        (6, "1H_2", "H", "1H", 8.55), (7, "1H_3", "H", "1H", 7.18), (8, "1H_4", "H", "1H", 7.56),
    ]),
    ("pyrrole",   10, [
        (0, "15N", "N", "15N", 145.0), (1, "13C_2", "C", "13C", 118.5), (2, "13C_3", "C", "13C", 108.4),
        (5, "1H_NH", "H", "1H", 7.75), (6, "1H_2", "H", "1H", 6.68), (7, "1H_3", "H", "1H", 6.22),
    ]),
    ("furan",      9, [
        (0, "17O", "O", "17O", 240.1), (1, "13C_2", "C", "13C", 143.0), (2, "13C_3", "C", "13C", 110.1),
        (5, "1H_2", "H", "1H", 7.40), (6, "1H_3", "H", "1H", 6.37),
    ]),
    ("thiophene",  9, [
        (0, "33S", "S", "33S", 221.0), (1, "13C_2", "C", "13C", 125.5), (2, "13C_3", "C", "13C", 127.3),
        (5, "1H_2", "H", "1H", 7.30), (6, "1H_3", "H", "1H", 7.09),
    ]),
]


def _isotope_element(label: str) -> str:
    """Extract chemical element symbol from an isotope label such as ``'15N_term'`` or ``'19F'``."""
    head = label.split("_")[0]
    return "".join(ch for ch in head if ch.isalpha())


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _expand_braces(tok: str) -> list[str]:
    m = re.match(r"^([^{]*)\{([^}]+)\}(.*)$", tok)
    if not m:
        return [tok]
    pre, mid, post = m.groups()
    return [pre + p + post for p in mid.split(",")]


def load_gmtkn55_subset_defs(gmtkn_root: str | Path, subset: str, *, w4_canary: bool = False) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse GMTKN55 ``.res`` file without PySCF dependencies, returning reactions and unique species."""
    raw_sub = "S66" if subset == "S66-disp" else subset
    res_path = Path(gmtkn_root) / raw_sub / ".res"
    if not res_path.is_file():
        raise FileNotFoundError(f"GMTKN55 subset '{raw_sub}' missing .res at {res_path}")
    rxns: list[dict[str, Any]] = []
    for raw in res_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line.startswith("$tmer"):
            continue
        toks = line.split()
        ix, iw = toks.index("x"), toks.index("$w")
        sp_toks = [x for t in toks[1:ix] for x in _expand_braces(t)]
        sps = [s.split("/")[0] for s in sp_toks]
        coefs = [int(c) for c in toks[ix + 1 : iw]]
        ref = float(toks[iw + 1])
        label = toks[iw + 4] if len(toks) > iw + 4 else f"{raw_sub}_{len(rxns) + 1}"
        rxns.append({"index": len(rxns) + 1, "label": label, "species": sps, "coefs": coefs, "ref_kcal": ref})

    if subset == "S66-disp":
        rxns = rxns[23:46]
    elif subset == "W4-11" and w4_canary:
        rxns = [r for r in rxns if all(s.lower() in W4_CANARY_SPECIES for s in r["species"])]

    species = sorted({s for r in rxns for s in r["species"]})
    return rxns, species


def verify_nmr_nuclei_catalog(nmr_ccsdt_path: str | Path | None = None) -> dict[str, Any]:
    """Verify every Main-16 and Aromatic NMR nucleus index, element, and reference entry."""
    issues: list[str] = []
    main16_heavy = 0
    main16_proton = 0
    main16_detail: dict[str, Any] = {}

    ccsdt_data = None
    if nmr_ccsdt_path and Path(nmr_ccsdt_path).is_file():
        ccsdt_data = json.loads(Path(nmr_ccsdt_path).read_text(encoding="utf-8"))

    for mname, atoms, nucs in MAIN_GROUP_16:
        site_list = []
        ref_nucs = ccsdt_data["molecules"][mname]["nuclei"] if ccsdt_data and mname in ccsdt_data.get("molecules", {}) else None
        if ccsdt_data is not None and ref_nucs is None:
            issues.append(f"Main-16 molecule {mname} missing from CCSD(T) reference JSON")
        listed_keys = set()
        for idx, lbl in nucs:
            el = _isotope_element(lbl)
            if not (0 <= idx < len(atoms)):
                issues.append(f"Main-16 {mname}: atom_idx {idx} out of range (natm={len(atoms)})")
                actual_el = "?"
            else:
                actual_el = atoms[idx][0]
                if actual_el != el:
                    issues.append(f"Main-16 {mname}: atom[{idx}] is {actual_el}, expected {el} for {lbl}")
            rk = f"{idx}:{lbl}"
            listed_keys.add(rk)
            has_ref = (ref_nucs is not None) and (rk in ref_nucs)
            if ref_nucs is not None and not has_ref:
                issues.append(f"Main-16 {mname}: site {rk} missing from CCSD(T) reference JSON")
            if lbl.startswith("1H"):
                main16_proton += 1
            else:
                main16_heavy += 1
            site_list.append({"idx": idx, "label": lbl, "element": actual_el, "in_ccsdt_ref": has_ref})
        if ref_nucs is not None:
            extras = sorted(set(ref_nucs.keys()) - listed_keys)
            if extras:
                issues.append(f"Main-16 {mname}: extra unreferenced keys in CCSD(T) JSON: {extras}")
        main16_detail[mname] = {"natm": len(atoms), "n_sites": len(site_list), "sites": site_list}

    arom_counts: dict[str, int] = defaultdict(int)
    arom_detail: dict[str, Any] = {}
    ref_lookup: dict[str, tuple[str, int, str]] = {}
    for rname, spec in AROMATIC_REFS_SPEC.items():
        for rkey, ridx in spec["ref_indices"].items():
            ref_el = spec["atoms_check"].get(ridx, "?")
            if ref_el != _isotope_element(rkey):
                issues.append(f"Arom ref {rname}[{ridx}] element {ref_el} != {rkey}")
            ref_lookup[rkey] = (rname, ridx, ref_el)

    for mname, natm, nucs in AROMATICS_SPEC:
        sites = []
        for idx, lbl, exp_el, rkey, exp_shift in nucs:
            if not (0 <= idx < natm):
                issues.append(f"Aromatics {mname}: atom_idx {idx} >= natm {natm}")
            if exp_el != _isotope_element(lbl):
                issues.append(f"Aromatics {mname}: label {lbl} conflicts with expected element {exp_el}")
            if rkey not in ref_lookup:
                issues.append(f"Aromatics {mname}: unknown reference key {rkey}")
            elif ref_lookup[rkey][2] != exp_el:
                issues.append(f"Aromatics {mname}: ref {rkey} element {ref_lookup[rkey][2]} != {exp_el}")
            arom_counts[rkey] += 1
            sites.append({"idx": idx, "label": lbl, "element": exp_el, "ref_key": rkey, "exp_ppm": exp_shift})
        arom_detail[mname] = {"natm": natm, "n_sites": len(sites), "sites": sites}

    return {
        "valid": len(issues) == 0,
        "issues": issues,
        "main16": {
            "n_molecules": len(MAIN_GROUP_16),
            "n_heavy_nuclei": main16_heavy,
            "n_proton_nuclei": main16_proton,
            "n_total_nuclei": main16_heavy + main16_proton,
            "ccsdt_ref_checked": ccsdt_data is not None,
            "molecules": main16_detail,
        },
        "aromatics": {
            "n_molecules": len(AROMATICS_SPEC),
            "n_extra_ref_molecules": sum(1 for s in AROMATIC_REFS_SPEC.values() if s["group"] == "arom_ref"),
            "n_shared_main16_ref_molecules": sum(1 for s in AROMATIC_REFS_SPEC.values() if s["group"] == "main16"),
            "sites_by_isotope": dict(arom_counts),
            "n_total_sites": sum(arom_counts.values()),
            "molecules": arom_detail,
        },
        "nmr_records_per_full_config": len(MAIN_GROUP_16) + len(AROMATICS_SPEC) + 2,
    }


def build_expected_manifest(
    configs: list[str],
    *,
    gmtkn_root: str | Path | None = None,
    include_ni_all7: bool = True,
    configs_without_disp_and_arom: set[str] | None = None,
    ase_species: list[str] | None = None,
    tm_species: list[str] | None = None,
) -> dict[str, Any]:
    """Enumerate every expected energy and NMR key dynamically (zero hardcoded denominators)."""
    partial_cfgs = configs_without_disp_and_arom or set()

    # Default species lists matching run_aromatics_bench.py and run_mol_pilot.py
    ase_list = ase_species or [
        "1_azabutadiene", "2_azabutadiene", "2_vinylbutadiene", "H2O", "H2S", "NH3",
        "benzene", "butadiene", "ethene", "furan", "methanimine", "naphthalene",
        "pyridine", "pyrrole", "thiophene", "vinylalcohol", "vinylamine", "vinylthiol",
    ]
    tm_list = tm_species or [
        "CO", "Cu2O2_bisoxo", "Cu2O2_peroxo", "Cu2O2_peroxo_T", "CuCl4_2m_D2d", "CuCl4_2m_D4h",
        "FeCO4_T", "FeCO5_S0", "FeCO6_2p_HS", "FeCO6_2p_LS", "FeH2O6_2p_HS", "FeH2O6_2p_LS",
        "FeNCH6_2p_HS", "FeNCH6_2p_LS", "FeNH36_2p_HS", "FeNH36_2p_LS", "FeO+_quartet", "FeO+_sextet",
    ]
    ni_tz4_species = sorted({sp for _, s0, s1, _, is_tz4, _ in NI_REFS if is_tz4 for sp in (s0, s1)})
    ni_all7_species = sorted({sp for _, s0, s1, _, _, _ in NI_REFS for sp in (s0, s1)})
    ni_species = ni_all7_species if include_ni_all7 else ni_tz4_species

    m8_species_by_sub: dict[str, list[str]] = {}
    if gmtkn_root and Path(gmtkn_root).is_dir():
        for sub in M8_SUBSETS:
            _, sps = load_gmtkn55_subset_defs(gmtkn_root, sub, w4_canary=(sub == "W4-11"))
            m8_species_by_sub[sub] = sps

    expected_energy: dict[str, dict[str, str]] = {}
    expected_nmr: dict[str, dict[str, Any]] = {}
    per_cfg_counts: dict[str, dict[str, int]] = {}

    for cfg in configs:
        e_cnt = 0
        n_cnt = 0
        is_partial = cfg in partial_cfgs
        for sub, sps in m8_species_by_sub.items():
            if is_partial and sub in ("S66-disp", "ADIM6"):
                continue
            bas = M8_BASIS_MAP[sub]
            for sp in sps:
                expected_energy[f"{cfg}|{sub}|{bas}|{sp}"] = {"cfg": cfg, "suite": sub, "basis": bas, "species": sp}
                e_cnt += 1
        for sp in ase_list:
            expected_energy[f"{cfg}|ASE|def2-tzvp|{sp}"] = {"cfg": cfg, "suite": "ASE", "basis": "def2-tzvp", "species": sp}
            e_cnt += 1
        for sp in tm_list:
            expected_energy[f"{cfg}|TM|def2-tzvp|{sp}"] = {"cfg": cfg, "suite": "TM", "basis": "def2-tzvp", "species": sp}
            e_cnt += 1
        for sp in ni_species:
            expected_energy[f"{cfg}|NI|def2-tzvp|{sp}"] = {
                "cfg": cfg,
                "suite": "NI",
                "basis": "def2-tzvp",
                "species": sp,
                "tier": "TZ4" if sp in ni_tz4_species else "ALL7_extra",
            }
            e_cnt += 1

        for mname, atoms, nucs in MAIN_GROUP_16:
            expected_nmr[f"{cfg}|main16|{mname}"] = {
                "cfg": cfg,
                "group": "main16",
                "molecule": mname,
                "expected_natm": len(atoms),
                "n_scored_nuclei": len(nucs),
            }
            n_cnt += 1
        if not is_partial:
            for rname in ("CS2", "TMS"):
                expected_nmr[f"{cfg}|arom_ref|{rname}"] = {
                    "cfg": cfg,
                    "group": "arom_ref",
                    "molecule": rname,
                    "expected_natm": AROMATIC_REFS_SPEC[rname]["natm"],
                    "n_scored_nuclei": len(AROMATIC_REFS_SPEC[rname]["ref_indices"]),
                }
                n_cnt += 1
            for mname, natm, nucs in AROMATICS_SPEC:
                expected_nmr[f"{cfg}|arom|{mname}"] = {
                    "cfg": cfg,
                    "group": "arom",
                    "molecule": mname,
                    "expected_natm": natm,
                    "n_scored_nuclei": len(nucs),
                }
                n_cnt += 1
        per_cfg_counts[cfg] = {"expected_energy": e_cnt, "expected_nmr": n_cnt}

    return {
        "n_configs": len(configs),
        "configs": list(configs),
        "include_ni_all7": bool(include_ni_all7),
        "gmtkn_loaded": bool(m8_species_by_sub),
        "m8_species_counts": {k: len(v) for k, v in m8_species_by_sub.items()},
        "per_config_counts": per_cfg_counts,
        "total_expected_energy": len(expected_energy),
        "total_expected_nmr": len(expected_nmr),
        "expected_energy": expected_energy,
        "expected_nmr": expected_nmr,
    }


@dataclass
class AttemptRecord:
    """Single preserved observation from a JSONL shard (never silently overwritten)."""

    attempt_id: str
    key: str
    kind: str  # "energy" or "nmr"
    source_file: str
    line_no: int
    schema_valid: bool
    schema_errors: list[str]
    converged: bool | None
    e_scf: float | None
    e_tot: float | None
    s2: float | None
    rec: dict[str, Any]
    status: str = "pending"
    reason: str = ""
    superseded_by: str | None = None
    delta_escf_kcal: float | None = None
    delta_etot_kcal: float | None = None


def validate_energy_record(rec: Any) -> list[str]:
    """Validate an energy JSONL record payload against the TenXC v7.2 schema."""
    errs: list[str] = []
    if not isinstance(rec, dict):
        return ["rec is not a JSON object"]
    if not _is_finite_number(rec.get("e_tot")):
        errs.append("missing or non-finite e_tot")
    if not _is_finite_number(rec.get("e_scf")):
        errs.append("missing or non-finite e_scf")
    if not isinstance(rec.get("converged"), bool):
        errs.append("missing or non-bool converged flag")
    if "s2" in rec and rec["s2"] is not None and not _is_finite_number(rec["s2"]):
        errs.append("non-finite s2")
    return errs


def validate_nmr_record(rec: Any, expected_natm: int | None = None) -> list[str]:
    """Validate an NMR JSONL record payload against the TenXC v7.2 schema."""
    errs: list[str] = []
    if not isinstance(rec, dict):
        return ["rec is not a JSON object"]
    if not isinstance(rec.get("converged"), bool):
        errs.append("missing or non-bool converged flag")
    iso = rec.get("iso_tot")
    if not isinstance(iso, list) or len(iso) == 0:
        errs.append("missing or empty iso_tot array")
    else:
        if not all(_is_finite_number(v) for v in iso):
            errs.append("non-finite values in iso_tot")
        if expected_natm is not None and len(iso) != expected_natm:
            errs.append(f"iso_tot length {len(iso)} != expected natm {expected_natm}")
    if "e_tot" in rec and not _is_finite_number(rec["e_tot"]):
        errs.append("non-finite e_tot")
    return errs


def _canonical_attempt_sort_key(a: AttemptRecord) -> tuple:
    """Deterministic tie-breaker independent of glob ordering (uses explicit metadata first)."""
    run_id = str(a.rec.get("run_id", ""))
    ts = str(a.rec.get("timestamp", ""))
    sha = str(a.rec.get("git_sha", ""))
    return (ts, run_id, sha, Path(a.source_file).name, a.line_no)


def ingest_and_audit_shards(
    shard_paths: list[Path],
    *,
    kind: str,
    expected_keys: dict[str, dict[str, Any]] | None = None,
    escf_tol_ha: float = 1e-6,
    etot_tol_ha: float = 1e-5,
    nmr_tol_ppm: float = 1e-3,
    allow_higher_energy_supersede: bool = True,
) -> dict[str, Any]:
    """Ingest all JSONL shards, preserve every attempt, and resolve canonical records deterministically.

    Unlike archived ``analyze_v71_sc.py``, this function NEVER relies on alphabetical
    filename overwriting, NEVER suppresses malformed JSON lines, and ALWAYS enforces
    ``converged=True`` before accepting a record for scoring.
    """
    if kind not in ("energy", "nmr"):
        raise ValueError(f"Unsupported kind={kind!r}")

    parse_errors: list[dict[str, Any]] = []
    attempts_by_key: dict[str, list[AttemptRecord]] = defaultdict(list)
    source_digests: dict[str, str] = {}

    for p in sorted(set(Path(x) for x in shard_paths), key=lambda x: str(x)):
        if not p.is_file():
            continue
        raw_bytes = p.read_bytes()
        source_digests[str(p)] = hashlib.sha256(raw_bytes).hexdigest()
        for line_no, raw_line in enumerate(raw_bytes.decode("utf-8", errors="replace").splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception as exc:
                parse_errors.append({
                    "source_file": str(p),
                    "line_no": line_no,
                    "error": f"{type(exc).__name__}: {exc}",
                    "snippet": line[:120],
                })
                continue
            if not isinstance(obj, dict) or "key" not in obj or "rec" not in obj:
                parse_errors.append({
                    "source_file": str(p),
                    "line_no": line_no,
                    "error": "JSON object missing required 'key' or 'rec' fields",
                    "snippet": line[:120],
                })
                continue
            key = str(obj["key"])
            rec = obj["rec"]
            exp_meta = expected_keys.get(key) if expected_keys else None
            if kind == "energy":
                s_errs = validate_energy_record(rec)
                e_scf = float(rec["e_scf"]) if _is_finite_number(rec.get("e_scf")) else None
                e_tot = float(rec["e_tot"]) if _is_finite_number(rec.get("e_tot")) else None
                s2 = float(rec["s2"]) if _is_finite_number(rec.get("s2")) else None
            else:
                exp_natm = exp_meta.get("expected_natm") if exp_meta else None
                s_errs = validate_nmr_record(rec, expected_natm=exp_natm)
                e_scf = float(rec["e_scf"]) if _is_finite_number(rec.get("e_scf")) else None
                e_tot = float(rec["e_tot"]) if _is_finite_number(rec.get("e_tot")) else None
                s2 = None
            conv = rec.get("converged") if isinstance(rec, dict) and isinstance(rec.get("converged"), bool) else None
            aid = f"{p.name}:L{line_no}"
            attempts_by_key[key].append(
                AttemptRecord(
                    attempt_id=aid,
                    key=key,
                    kind=kind,
                    source_file=str(p),
                    line_no=line_no,
                    schema_valid=(len(s_errs) == 0),
                    schema_errors=s_errs,
                    converged=conv,
                    e_scf=e_scf,
                    e_tot=e_tot,
                    s2=s2,
                    rec=rec if isinstance(rec, dict) else {},
                )
            )

    accepted: dict[str, dict[str, Any]] = {}
    rejected_keys: list[dict[str, Any]] = []
    conflicting_keys: list[dict[str, Any]] = []
    superseding_keys: list[dict[str, Any]] = []
    duplicate_keys: list[dict[str, Any]] = []
    all_attempts_out: dict[str, list[dict[str, Any]]] = {}

    for key in sorted(attempts_by_key.keys()):
        attempts = attempts_by_key[key]
        valid_conv: list[AttemptRecord] = []
        for a in attempts:
            if not a.schema_valid:
                a.status = "rejected_schema"
                a.reason = "; ".join(a.schema_errors)
            elif a.converged is not True:
                a.status = "rejected_unconverged"
                a.reason = f"converged={a.converged!r}"
            else:
                valid_conv.append(a)

        if not valid_conv:
            rejected_keys.append({
                "key": key,
                "n_attempts": len(attempts),
                "reasons": [f"{a.attempt_id}:{a.status}({a.reason})" for a in attempts],
            })
            all_attempts_out[key] = [asdict(a) for a in attempts]
            continue

        if kind == "energy":
            # Order-independent resolution: lowest converged e_scf wins if variational repair occurred;
            # identical e_scf with conflicting e_tot flags a real mismatch!
            min_escf = min(a.e_scf for a in valid_conv if a.e_scf is not None)
            lowest_group = [a for a in valid_conv if a.e_scf is not None and abs(a.e_scf - min_escf) <= escf_tol_ha]
            higher_group = [a for a in valid_conv if a not in lowest_group]

            etots_low = [a.e_tot for a in lowest_group if a.e_tot is not None]
            spread_etot = (max(etots_low) - min(etots_low)) if etots_low else 0.0
            if spread_etot > etot_tol_ha:
                for a in lowest_group:
                    a.status = "conflict_mismatch"
                    a.reason = f"same e_scf (within {escf_tol_ha:.1e} Ha) but e_tot spread {spread_etot:.3e} Ha > {etot_tol_ha:.1e} Ha"
                for a in higher_group:
                    a.status = "conflict_higher_energy"
                    a.reason = "co-present with unresolved conflict at lower e_scf"
                conflicting_keys.append({
                    "key": key,
                    "spread_etot_ha": float(spread_etot),
                    "attempts": [
                        {"attempt_id": a.attempt_id, "e_scf": a.e_scf, "e_tot": a.e_tot, "s2": a.s2}
                        for a in valid_conv
                    ],
                })
                all_attempts_out[key] = [asdict(a) for a in attempts]
                continue

            if higher_group and not allow_higher_energy_supersede:
                for a in valid_conv:
                    a.status = "conflict_mismatch"
                    a.reason = "distinct converged e_scf roots with supersede disabled"
                conflicting_keys.append({
                    "key": key,
                    "spread_escf_ha": float(max(a.e_scf for a in valid_conv if a.e_scf is not None) - min_escf),
                    "attempts": [
                        {"attempt_id": a.attempt_id, "e_scf": a.e_scf, "e_tot": a.e_tot, "s2": a.s2}
                        for a in valid_conv
                    ],
                })
                all_attempts_out[key] = [asdict(a) for a in attempts]
                continue

            lowest_group.sort(key=_canonical_attempt_sort_key)
            winner = lowest_group[0]
            winner.status = "accepted"
            winner.reason = "canonical_lowest_converged_escf" if higher_group else "canonical_converged"
            accepted[key] = winner.rec

            for dup in lowest_group[1:]:
                dup.status = "superseded_duplicate"
                dup.superseded_by = winner.attempt_id
                dup.delta_escf_kcal = (dup.e_scf - winner.e_scf) * KCAL_PER_HA if (dup.e_scf is not None and winner.e_scf is not None) else 0.0
                dup.delta_etot_kcal = (dup.e_tot - winner.e_tot) * KCAL_PER_HA if (dup.e_tot is not None and winner.e_tot is not None) else 0.0
                dup.reason = "matching converged duplicate"
                duplicate_keys.append({"key": key, "winner": winner.attempt_id, "duplicate": dup.attempt_id})

            for hi in higher_group:
                hi.status = "superseded_higher_energy"
                hi.superseded_by = winner.attempt_id
                hi.delta_escf_kcal = (winner.e_scf - hi.e_scf) * KCAL_PER_HA if (hi.e_scf is not None and winner.e_scf is not None) else None
                hi.delta_etot_kcal = (winner.e_tot - hi.e_tot) * KCAL_PER_HA if (hi.e_tot is not None and winner.e_tot is not None) else None
                hi.reason = f"superseded by lower-energy converged root {winner.attempt_id} (dE_scf={hi.delta_escf_kcal:+.3f} kcal/mol)"
                superseding_keys.append({
                    "key": key,
                    "winner": winner.attempt_id,
                    "superseded": hi.attempt_id,
                    "delta_escf_kcal": hi.delta_escf_kcal,
                    "delta_etot_kcal": hi.delta_etot_kcal,
                    "winner_s2": winner.s2,
                    "superseded_s2": hi.s2,
                })

            # Also record rejected attempts that were repaired by a converged winner
            for rej in attempts:
                if rej.status == "rejected_unconverged":
                    rej.superseded_by = winner.attempt_id
                    superseding_keys.append({
                        "key": key,
                        "winner": winner.attempt_id,
                        "superseded": rej.attempt_id,
                        "reason": "converged_repaired_unconverged",
                        "winner_s2": winner.s2,
                        "superseded_s2": rej.s2,
                    })
        else:
            # NMR: check iso_tot agreement across all converged attempts
            valid_conv.sort(key=_canonical_attempt_sort_key)
            ref_iso = np.asarray(valid_conv[0].rec["iso_tot"], dtype=np.float64)
            max_diff = 0.0
            for other in valid_conv[1:]:
                oth_iso = np.asarray(other.rec["iso_tot"], dtype=np.float64)
                if oth_iso.shape != ref_iso.shape:
                    max_diff = float("inf")
                else:
                    max_diff = max(max_diff, float(np.max(np.abs(oth_iso - ref_iso))))
            if max_diff > nmr_tol_ppm:
                for a in valid_conv:
                    a.status = "conflict_mismatch"
                    a.reason = f"converged NMR iso_tot differs by {max_diff:.4f} ppm > {nmr_tol_ppm} ppm"
                conflicting_keys.append({"key": key, "max_diff_ppm": float(max_diff), "n_attempts": len(valid_conv)})
                all_attempts_out[key] = [asdict(a) for a in attempts]
                continue
            winner = valid_conv[0]
            winner.status = "accepted"
            winner.reason = "canonical_converged"
            accepted[key] = winner.rec
            for dup in valid_conv[1:]:
                dup.status = "superseded_duplicate"
                dup.superseded_by = winner.attempt_id
                dup.reason = "matching converged NMR duplicate"
                duplicate_keys.append({"key": key, "winner": winner.attempt_id, "duplicate": dup.attempt_id})

        all_attempts_out[key] = [asdict(a) for a in attempts]

    expected_set = set(expected_keys.keys()) if expected_keys else set()
    accepted_set = set(accepted.keys())
    observed_set = set(attempts_by_key.keys())

    missing_keys = sorted(expected_set - accepted_set) if expected_keys else []
    unexpected_keys = sorted(observed_set - expected_set) if expected_keys else []

    return {
        "kind": kind,
        "source_files": source_digests,
        "summary": {
            "n_expected": len(expected_set),
            "n_observed_keys": len(observed_set),
            "n_total_attempts": sum(len(v) for v in attempts_by_key.values()),
            "n_accepted": len(accepted_set),
            "n_missing": len(missing_keys),
            "n_unexpected": len(unexpected_keys),
            "n_rejected_only": len(rejected_keys),
            "n_conflicting": len(conflicting_keys),
            "n_superseding": len(superseding_keys),
            "n_duplicates": len(duplicate_keys),
            "n_parse_errors": len(parse_errors),
        },
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
        "rejected_keys": rejected_keys,
        "conflicting_keys": conflicting_keys,
        "superseding_keys": superseding_keys,
        "duplicate_keys": duplicate_keys,
        "parse_errors": parse_errors,
        "accepted": accepted,
        "attempts": all_attempts_out,
    }


def audit_parquet_proto_shards(results_dir: str | Path) -> dict[str, Any]:
    """Audit archived prototype shards under ``parquet-proto/results/`` for duplicates & coverage."""
    rdir = Path(results_dir)
    report: dict[str, Any] = {"results_dir": str(rdir), "families": {}}
    family_globs = {
        "mol_gmtkn55_m8": "mol_gmtkn55_m8*.jsonl",
        "mol_tm_mr": "mol_tm_mr*.jsonl",
        "mol_aromatics": "mol_aromatics*.jsonl",
        "mol_mr_os_ring": "mol_mr_os_ring*.jsonl",
        "mol_v7_diff_hi": "mol_v7_diff_hi*.jsonl",
    }
    for fam, pat in family_globs.items():
        files = sorted(rdir.glob(pat))
        key_hits: dict[str, list[tuple[str, int]]] = defaultdict(list)
        parse_errs = 0
        total_lines = 0
        for p in files:
            for lno, raw in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
                s = raw.strip()
                if not s:
                    continue
                total_lines += 1
                try:
                    obj = json.loads(s)
                    k = str(obj.get("key", f"__nokey_L{lno}"))
                    key_hits[k].append((p.name, lno))
                except Exception:
                    parse_errs += 1
        dups = {k: v for k, v in key_hits.items() if len(v) > 1}
        report["families"][fam] = {
            "files": [f.name for f in files],
            "total_lines": total_lines,
            "unique_keys": len(key_hits),
            "duplicate_key_count": len(dups),
            "parse_errors": parse_errs,
            "sample_duplicates": {k: dups[k] for k in sorted(dups)[:5]},
        }
    return report


def audit_archived_v71_summary(
    *,
    gmtkn_root: str | Path | None = None,
    nmr_ccsdt_path: str | Path | None = None,
    benchmark_evidence_path: str | Path | None = None,
) -> dict[str, Any]:
    """Produce the formal Milestone 0 audit report reconciling the archived v7.1 sweep counts & flaws."""
    partial_3 = {"sc_a32_x35", "sc_a35_x32", "sc_a38_x30"}
    all_11 = list(V71_SWEEP_CONFIGS.keys())

    manifest_tz4 = build_expected_manifest(
        all_11, gmtkn_root=gmtkn_root, include_ni_all7=False, configs_without_disp_and_arom=partial_3
    )
    manifest_all7_full = build_expected_manifest(
        all_11, gmtkn_root=gmtkn_root, include_ni_all7=True, configs_without_disp_and_arom=set()
    )
    nuclei_audit = verify_nmr_nuclei_catalog(nmr_ccsdt_path=nmr_ccsdt_path)

    evidence_check: dict[str, Any] = {}
    if benchmark_evidence_path and Path(benchmark_evidence_path).is_file():
        ev = json.loads(Path(benchmark_evidence_path).read_text(encoding="utf-8"))
        sweep = ev.get("development_sweep", {})
        evidence_check = {
            "n_sweep_configs_in_evidence": len(sweep),
            "configs_missing_s66_adim6": [k for k, v in sweep.items() if v.get("S66-disp") is None or v.get("ADIM6") is None],
            "configs_missing_arom_nmr": [k for k, v in sweep.items() if v.get("arom_n") != "5/5"],
            "configs_missing_ni_all7": [k for k, v in sweep.items() if v.get("ALL7") is None],
            "v71_raw_rows_used_thc_all_false_bug": all(
                r.get("used_thc") is False for r in ev.get("v71_raw_rows", [])
            ),
        }

    return {
        "audit_findings": {
            "hardcoded_7arm_denominator_bug": (
                "analyze_v71_sc.py:99 printed 7*330=2310 and 7*23=161 despite CONFIG_ORDER having 11 configs; "
                "run_v71_sc_energy.py scheduled 325 species/config (TZ4 only, not 330 ALL7)."
            ),
            "exact_archived_energy_reconciliation": {
                "expected_8_full_tz4_plus_3_partial": manifest_tz4["total_expected_energy"],
                "expected_11_full_all7": manifest_all7_full["total_expected_energy"],
                "archived_observed_reported": 3342,
                "extra_partial_all7_records": 3342 - manifest_tz4["total_expected_energy"] if manifest_tz4["gmtkn_loaded"] else None,
                "flagged_unconverged_keys": [
                    "m8_a25|NI|def2-tzvp|Ni_gH2_S1_vert",
                    "sc_a42_45|NI|def2-tzvp|Ni_gH2_S1_vert",
                ],
            },
            "exact_archived_nmr_reconciliation": {
                "expected_8_full_plus_3_main16": manifest_tz4["total_expected_nmr"],
                "expected_11_full": manifest_all7_full["total_expected_nmr"],
                "archived_observed_reported": 232,
                "exact_match": manifest_tz4["total_expected_nmr"] == 232,
                "decomposition": "8 * (16 main16 + 5 arom + 2 arom_ref [TMS, CS2]) + 3 * 16 main16 = 184 + 48 = 232",
            },
            "silent_overwrite_bug": (
                "analyze_v71_sc.py:72-85 overwrote duplicate keys by sorted filename order (requiring "
                "fix_v71_ground_states.py to use 'zzzz_gs_fix' filename hack) and swallowed JSON errors."
            ),
            "unconverged_filtering_bug": (
                "analyze_v71_sc.py warned on unconverged records at line 102 but never excluded unconverged "
                "energy or NMR rows from scoring; run_v71_sc_nmr.py:52 load_done ignored converged flag."
            ),
        },
        "manifest_tz4_partial": {k: v for k, v in manifest_tz4.items() if k not in ("expected_energy", "expected_nmr")},
        "manifest_all7_full": {k: v for k, v in manifest_all7_full.items() if k not in ("expected_energy", "expected_nmr")},
        "nuclei_verification": nuclei_audit,
        "benchmark_evidence_check": evidence_check,
    }


def score_ni_suite_strict(accepted_energy: dict[str, dict[str, Any]], config: str) -> dict[str, Any]:
    """Score Ni(II) TZ4 and ALL7 strictly requiring converged=True accepted records."""
    per_rxn: dict[str, Any] = {}
    tz4_errs: list[float] = []
    all7_errs: list[float] = []
    tz4_missing: list[str] = []
    all7_missing: list[str] = []
    signs_correct = 0
    signs_total = 0

    for lbl, s0, s1, ref, is_tz4, ref_level in NI_REFS:
        k0 = f"{config}|NI|def2-tzvp|{s0}"
        k1 = f"{config}|NI|def2-tzvp|{s1}"
        r0 = accepted_energy.get(k0)
        r1 = accepted_energy.get(k1)
        if r0 is None or r1 is None or (not r0.get("converged")) or (not r1.get("converged")):
            miss = [k for k, r in ((k0, r0), (k1, r1)) if r is None or not r.get("converged")]
            all7_missing.extend(miss)
            if is_tz4:
                tz4_missing.extend(miss)
            per_rxn[lbl] = {"status": "incomplete", "missing_or_unconverged": miss, "ref_kcal": ref, "ref_level": ref_level}
            continue
        de = (float(r1["e_tot"]) - float(r0["e_tot"])) * KCAL_PER_HA
        err = de - ref
        sign_ok = (de * ref) > 0.0
        if lbl != "Ni_gH2_a":  # 6 unique complexes (vertical + adiabatic share Ni(gH)2 S=0 sign)
            signs_total += 1
            signs_correct += int(sign_ok)
        all7_errs.append(err)
        if is_tz4:
            tz4_errs.append(err)
        per_rxn[lbl] = {
            "status": "ok",
            "pred_kcal": round(de, 4),
            "ref_kcal": ref,
            "signed_err_kcal": round(err, 4),
            "abs_err_kcal": round(abs(err), 4),
            "sign_correct": sign_ok,
            "s2_s0": r0.get("s2"),
            "s2_s1": r1.get("s2"),
            "is_tz4": is_tz4,
            "ref_level": ref_level,
        }

    return {
        "config": config,
        "tz4_complete": len(tz4_missing) == 0,
        "tz4_mae_kcal": (round(float(np.mean(np.abs(tz4_errs))), 4) if len(tz4_missing) == 0 else None),
        "tz4_mse_kcal": (round(float(np.mean(tz4_errs)), 4) if len(tz4_missing) == 0 else None),
        "tz4_missing": tz4_missing,
        "all7_complete": len(all7_missing) == 0,
        "all7_mae_kcal": (round(float(np.mean(np.abs(all7_errs))), 4) if len(all7_missing) == 0 else None),
        "all7_mse_kcal": (round(float(np.mean(all7_errs)), 4) if len(all7_missing) == 0 else None),
        "all7_missing": all7_missing,
        "signs_correct": f"{signs_correct}/{signs_total}",
        "reactions": per_rxn,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="TenXC v7.2 Milestone 0 Data Audit & Manifest Generator")
    ap.add_argument("--gmtkn-root", default="/mnt/homes/zwingel/loupdft/gmtkn55")
    ap.add_argument("--nmr-ref", default="/mnt/homes/zwingel/loupdft/parquet-proto/nmr/refs/nmr_ccsdt_pcsseg2.json")
    ap.add_argument("--parquet-results", default="/mnt/homes/zwingel/loupdft/parquet-proto/results")
    ap.add_argument("--evidence-json", default="")
    ap.add_argument("--energy-shards", nargs="*", default=[])
    ap.add_argument("--nmr-shards", nargs="*", default=[])
    ap.add_argument("--configs", default=",".join(V71_SWEEP_CONFIGS.keys()))
    ap.add_argument("--out-json", default="")
    args = ap.parse_args(argv)

    out: dict[str, Any] = {
        "v71_archived_audit": audit_archived_v71_summary(
            gmtkn_root=args.gmtkn_root if Path(args.gmtkn_root).is_dir() else None,
            nmr_ccsdt_path=args.nmr_ref if Path(args.nmr_ref).is_file() else None,
            benchmark_evidence_path=args.evidence_json if args.evidence_json else None,
        )
    }

    if args.parquet_results and Path(args.parquet_results).is_dir():
        out["parquet_proto_shard_audit"] = audit_parquet_proto_shards(args.parquet_results)

    cfg_list = [c.strip() for c in args.configs.split(",") if c.strip()]
    if args.energy_shards or args.nmr_shards:
        manifest = build_expected_manifest(
            cfg_list,
            gmtkn_root=args.gmtkn_root if Path(args.gmtkn_root).is_dir() else None,
            include_ni_all7=True,
        )
        if args.energy_shards:
            paths = [Path(p) for p in args.energy_shards]
            ea = ingest_and_audit_shards(paths, kind="energy", expected_keys=manifest["expected_energy"])
            out["energy_shard_audit"] = {k: v for k, v in ea.items() if k not in ("accepted", "attempts")}
        if args.nmr_shards:
            paths = [Path(p) for p in args.nmr_shards]
            na = ingest_and_audit_shards(paths, kind="nmr", expected_keys=manifest["expected_nmr"])
            out["nmr_shard_audit"] = {k: v for k, v in na.items() if k not in ("accepted", "attempts")}

    txt = json.dumps(out, indent=2)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(txt + "\n", encoding="utf-8")
        print(f"Wrote audit manifest to {args.out_json}")
    else:
        print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
