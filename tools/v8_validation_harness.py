#!/usr/bin/env python3
"""TenXC v8 Dual-Basis (TZVP+QZVP/CBS), 15-Subset Blind Holdout WTMAD-2, & Promotion Governance Harness.

Implements Workstream 5 (PLAN_TENXC_V8.md §0, §8, §9):
  1. Dual-Basis Governance (def2-TZVP + def2-QZVP + [T,Q] CBS):
     - Evaluates ALKBDE10 (10 rxns), W4-11* canary (24 rxns, incl. CO & N2), and SIE4x4 (16 rxns)
       under strictly exact RI (use_thc=False), computing exact correlation e_corr = e_tot - e_scf
       (immune to unscaled TenXCV7Result.e_c_mr_os and valid for any v8 correlation channel).
     - Extrapolates [T,Q] CBS via Neese & Valeev (JCTC 7, 33 (2011): alpha=7.88 SCF, beta=2.97 corr)
       and Helgaker et al. (JCP 106, 9639 (1997): X^-3 corr + QZ SCF), with full component shift
       decomposition (E_scf, E_c_dyson, E_corr_other).
  2. Expanded 15-Subset Strictly Disjoint Blind GMTKN55 Holdout (393 rxns, 709 species):
     - Enforces zero overlap with dev panels (M8, S66-disp, W4-11*) via v72_holdout_suite.
     - Primary global blind gate: subset-clustered (K=15) paired bootstrap (10,000 draws,
       deterministic seed) on GMTKN55 WTMAD-2 (Goerigk et al., PCCP 19, 32184 (2017):
       w_s = 56.84 / mean(|ref_s|)), eliminating W4-11-holdout scale domination & shared-atom
       pseudoreplication.
     - Companion scorecards: equal-subset-weighted WTMAD-2, 5-family paired bootstrap
       (barriers, charged_sie, noncovalent, thermochem, aromatic_conj), 15 per-subset scores,
       M6-8 continuity score, and zero-unreported-exclusion enforcement.
  3. Unified Blind 3d-TM (n=5) & Heavy/TM NMR (8 main-group / 14 heavy + 5 1H + Cr(CO)6, VOCl3)
     tiny-panel scorer & TenXC v8 promotion decision evaluator.

References:
  - Goerigk et al., Phys. Chem. Chem. Phys. 19, 32184 (2017) (GMTKN55 & WTMAD-2).
  - Neese & Valeev, J. Chem. Theory Comput. 7, 33 (2011) (def2-TZVP/QZVP CBS extrapolation).
  - Helgaker et al., J. Chem. Phys. 106, 9639 (1997) (X^-3 correlation CBS extrapolation).
  - Efron & Tibshirani, An Introduction to the Bootstrap (1993) (paired cluster bootstrap).
  - Pierloot, Phung & Domingo, J. Chem. Theory Comput. 13, 537 (2017) (3d-TM spin states).
  - Radon, Phys. Chem. Chem. Phys. 21, 4854 (2019) (octahedral TM spin splittings).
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

from v72_audit_manifest import KCAL_PER_HA, load_gmtkn55_subset_defs  # noqa: E402
from v72_bench_logger import (  # noqa: E402
    append_jsonl_record,
    collect_environment_metadata,
    compute_s2,
    now_timestamps,
    preflight_gpu_check,
)
from v72_holdout_suite import (  # noqa: E402
    HOLDOUT_GMTKN55_SPECS,
    NMR_HOLDOUT_MAIN_HEAVY,
    NMR_HOLDOUT_TM,
    _build_tenxc_for_preset,
    build_tm_holdout_catalog,
    load_holdout_gmtkn55_reactions,
    paired_cluster_bootstrap,
    score_holdout_nmr_jsonl,
    score_holdout_tm_jsonl,
    verify_holdout_disjointness,
)

# ---------------------------------------------------------------------------
# Constants & Gate Thresholds (PLAN_TENXC_V8.md §1, §8, §9)
# ---------------------------------------------------------------------------
WTMAD2_REF_SCALE = 56.84  # Goerigk et al., PCCP 19, 32184 (2017) mean |ref| across GMTKN55
NV2011_ALPHA_TQ = 7.88    # Neese & Valeev, JCTC 7, 33 (2011) def2-TZVP/QZVP SCF exponent
NV2011_BETA_TQ = 2.97     # Neese & Valeev, JCTC 7, 33 (2011) def2-TZVP/QZVP corr exponent

DUAL_BASIS_SPECS: tuple[tuple[str, bool], ...] = (
    ("ALKBDE10", False),
    ("W4-11", True),
    ("SIE4x4", False),
)

M6_8_SUBSETS: tuple[str, ...] = (
    "BHDIV10", "PX13", "TAUT15", "RG18", "IDISP", "S66-hb", "S66-mix", "YBDE18",
)
V8_NEW_7_SUBSETS: tuple[str, ...] = (
    "WCPT18", "G21IP", "RC21", "AHB21", "W4-11-holdout", "ISO34", "ISOL24",
)
ALL_15_HOLDOUT_SUBSETS: tuple[str, ...] = M6_8_SUBSETS + V8_NEW_7_SUBSETS

V8_M2_DUAL_BASIS_GATES: dict[str, dict[str, float]] = {
    "ALKBDE10": {"tzvp_mae_max": 6.20, "qzvp_mae_max": 3.80},
    "W4-11":    {"tzvp_mae_max": 9.50, "qzvp_mae_max": 6.50},
    "SIE4x4":   {"tzvp_mae_max": 3.50, "qzvp_mae_max": 3.50},
}

V8_M4_TINY_PANEL_GATES: dict[str, float] = {
    "tm_holdout_mae_max": 7.50,
    "heavy_nmr_non_reg_mae_max": 7.36,
    "heavy_nmr_stretch_mae_max": 6.50,
    "proton_nmr_mae_max": 0.22,
}


# ---------------------------------------------------------------------------
# Order-Independent Multi-Shard JSONL Loader (with Optional Preset Aliasing)
# ---------------------------------------------------------------------------
def load_merged_converged_cache(
    jsonl_paths: list[Path],
    *,
    preset_aliases: dict[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Load and merge converged records across one or more JSONLs, order-independently.

    Among multiple converged attempts for the same canonical key, retains the lowest
    variational ``e_scf``. Optionally remaps leading preset tokens (e.g. ``v7_1 -> v7_2``
    or ``B_rd100_tm -> v7_2_tm``) when combining archived v7.2 M6 shards with v8 shards.
    """
    aliases = preset_aliases or {}
    cache: dict[str, dict[str, Any]] = {}
    for path in sorted(set(Path(p) for p in jsonl_paths), key=lambda x: str(x)):
        if not path.is_file():
            continue
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            key = row.get("key")
            rec = row.get("rec", {})
            if not key or not rec.get("converged"):
                continue
            parts = str(key).split("|")
            if parts and parts[0] in aliases:
                parts[0] = aliases[parts[0]]
            canon_key = "|".join(parts)
            cur = cache.get(canon_key)
            if cur is None or float(rec.get("e_scf", float("inf"))) < float(cur.get("e_scf", float("inf"))):
                cache[canon_key] = rec
    return cache


# ---------------------------------------------------------------------------
# 1. Dual-Basis (def2-TZVP + def2-QZVP + [T,Q] CBS) Math, Runner & Scorer
# ---------------------------------------------------------------------------
def extrapolate_cbs_tq(rec_tz: dict[str, Any], rec_qz: dict[str, Any]) -> dict[str, float]:
    """Compute exact [T,Q] CBS total energy and component shifts from TZVP and QZVP records.

    Uses ``e_corr = e_tot - e_scf`` so the extrapolation is exact regardless of ``c_mr_os``
    scaling (remember ``TenXCV7Result.e_c_mr_os`` is stored unscaled!) and automatically
    includes any v8 post-SCF channels (Log-RPA/Pade OS-MR, unpaired-spin SOSEX, etc.).

    References:
      - Neese & Valeev, J. Chem. Theory Comput. 7, 33 (2011) (def2-TZVP/QZVP: alpha=7.88, beta=2.97).
      - Helgaker et al., J. Chem. Phys. 106, 9639 (1997) (X^-3 correlation + QZ SCF).
    """
    es_t = float(rec_tz["e_scf"])
    es_q = float(rec_qz["e_scf"])
    et_t = float(rec_tz["e_tot"])
    et_q = float(rec_qz["e_tot"])
    ec_t = et_t - es_t
    ec_q = et_q - es_q
    ed_t = float(rec_tz.get("e_c_dyson", 0.0))
    ed_q = float(rec_qz.get("e_c_dyson", 0.0))
    eo_t = ec_t - ed_t
    eo_q = ec_q - ed_q

    r_scf = math.exp(-NV2011_ALPHA_TQ * (math.sqrt(4.0) - math.sqrt(3.0)))
    es_nv = (es_q - r_scf * es_t) / (1.0 - r_scf)

    w_nv = (4.0 ** NV2011_BETA_TQ) / (4.0 ** NV2011_BETA_TQ - 3.0 ** NV2011_BETA_TQ)
    ec_nv = w_nv * ec_q - (w_nv - 1.0) * ec_t

    w_h3 = (4.0 ** 3) / (4.0 ** 3 - 3.0 ** 3)
    ec_h3 = w_h3 * ec_q - (w_h3 - 1.0) * ec_t

    return {
        "e_tot_tz": et_t,
        "e_tot_qz": et_q,
        "e_tot_cbs_nv2011": es_nv + ec_nv,
        "e_tot_cbs_qzscf_helg3": es_q + ec_h3,
        "d_tot_q_minus_t": et_q - et_t,
        "d_scf_q_minus_t": es_q - es_t,
        "d_dyson_q_minus_t": ed_q - ed_t,
        "d_corr_other_q_minus_t": eo_q - eo_t,
    }


def _run_species_robust_ri(
    mol,
    pname: str,
    cfg: dict[str, Any],
    *,
    allow_pbe_seed_fallback: bool = True,
    allow_ri_tiled_retry: bool = True,
) -> dict[str, Any]:
    """Run one species with strictly exact RI (use_thc=False), deterministic annealing, and PBE seed fallback."""
    from loupdft._lib import release_cached_devices

    t0 = time.perf_counter()
    base_common = dict(
        grid_level=3,
        coarse_grid_level=0,
        dyson_grid_level=1,
        nomega=16,
        frozen_core=True,
        lr_compress=1e-6,
        conv_tol=1e-8,
        conv_tol_grad=1e-5,
        max_cycle=120,
        level_shift=0.0,
        ozaki_slices=-1,
        single_switch=1e-4,
        use_thc=False,
    )

    def _exec(common_kw: dict[str, Any], dm0=None, force_ri_tiled: bool = False):
        prev_env = os.environ.get("LOUPDFT_V7_RI_TILED")
        if force_ri_tiled:
            os.environ["LOUPDFT_V7_RI_TILED"] = "1"
        try:
            with _build_tenxc_for_preset(mol, pname, cfg, common=common_kw) as tx:
                res = tx.kernel(dm0=dm0)
                if tx.used_thc:
                    raise AssertionError(f"Exact RI required for energy benchmark, but tx.used_thc=True ({pname})")
                dm_out = tx.make_rdm1()
                s2 = compute_s2(mol, res.mo_coeff, bool(tx.unrestricted))
                backend = str(getattr(tx, "corr_backend", ""))
                used_thc = bool(tx.used_thc)
            return res, dm_out, s2, backend, used_thc
        finally:
            release_cached_devices()
            if force_ri_tiled:
                if prev_env is None:
                    os.environ.pop("LOUPDFT_V7_RI_TILED", None)
                else:
                    os.environ["LOUPDFT_V7_RI_TILED"] = prev_env

    stage = "unshifted"
    force_tiled = False
    try:
        try:
            res, dm_last, s2, backend, used_thc = _exec(base_common, dm0=None, force_ri_tiled=False)
        except RuntimeError as exc:
            if allow_ri_tiled_retry and "device arena exhausted" in str(exc):
                stage = "unshifted_ri_tiled_retry"
                force_tiled = True
                res, dm_last, s2, backend, used_thc = _exec(base_common, dm0=None, force_ri_tiled=True)
            else:
                raise

        if not res.converged:
            # Deterministic level-shift annealing -> exact unshifted FP64 polish
            for ls, mc in ((0.30, 140), (0.50, 160)):
                stage = f"anneal_{ls:.2f}_polish_0.0"
                res_ls, dm_ls, _, _, _ = _exec(dict(base_common, level_shift=ls, max_cycle=mc), dm0=dm_last, force_ri_tiled=force_tiled)
                if res_ls.converged:
                    pol_kw = dict(base_common, level_shift=0.0, coarse_grid_level=None, single_switch=None)
                    res_p, dm_p, s2_p, be_p, ut_p = _exec(pol_kw, dm0=dm_ls, force_ri_tiled=force_tiled)
                    if res_p.converged:
                        res, dm_last, s2, backend, used_thc = res_p, dm_p, s2_p, be_p, ut_p
                        break
                    stage = f"anneal_{ls:.2f}_unpolished_failed"

        if (not res.converged) and allow_pbe_seed_fallback:
            # Deterministic PBE semilocal seed (handles hard open-shell radicals like t-HOOO!)
            from pyscf import dft as pyscf_dft

            is_uks = mol.spin != 0
            mf = (pyscf_dft.UKS(mol) if is_uks else pyscf_dft.RKS(mol)).density_fit(auxbasis="def2-universal-jkfit")
            mf.xc = "PBE"
            mf.grids.level = 1
            mf.conv_tol = 1e-6
            mf.max_cycle = 100
            mf.verbose = 0
            mf.kernel()
            dm_pbe = mf.make_rdm1()
            if is_uks:
                dm_pbe = (np.asarray(dm_pbe[0], dtype=np.float64), np.asarray(dm_pbe[1], dtype=np.float64))
            else:
                dm_pbe = np.asarray(dm_pbe, dtype=np.float64)

            stage = "pbe_seed_anneal_polish_0.0"
            res_ls, dm_ls, _, _, _ = _exec(dict(base_common, level_shift=0.35, max_cycle=160), dm0=dm_pbe, force_ri_tiled=force_tiled)
            if res_ls.converged:
                pol_kw = dict(base_common, level_shift=0.0, coarse_grid_level=None, single_switch=None, max_cycle=160)
                res_p, dm_p, s2_p, be_p, ut_p = _exec(pol_kw, dm0=dm_ls, force_ri_tiled=force_tiled)
                if res_p.converged:
                    res, dm_last, s2, backend, used_thc = res_p, dm_p, s2_p, be_p, ut_p
                else:
                    stage = "pbe_seed_unpolished_failed"
            else:
                stage = "pbe_seed_anneal_failed"

        gc.collect()
        return {
            "e_tot": float(res.e_tot),
            "e_scf": float(res.e_scf),
            "e_xc_sr": float(res.e_xc_sr),
            "e_drpa_lr": float(res.e_drpa_lr),
            "e_c_dyson": float(res.e_c_dyson),
            "e_c_mr_os": float(res.e_c_mr_os),
            "x_min": float(res.x_min),
            "converged": bool(res.converged),
            "n_iter": int(res.n_iter),
            "stage": stage,
            "s2": round(float(s2), 5),
            "used_thc": used_thc,
            "corr_backend": backend,
            "nao": int(mol.nao),
            "wall_s": round(time.perf_counter() - t0, 3),
        }
    except Exception as exc:
        release_cached_devices()
        gc.collect()
        return {
            "converged": False,
            "error": f"{type(exc).__name__}: {exc}",
            "stage": stage,
            "nao": int(mol.nao),
            "wall_s": round(time.perf_counter() - t0, 3),
        }


def run_dual_basis_suite(
    gmtkn_root: str | Path,
    preset_specs: list[tuple[str, dict[str, Any]]],
    *,
    out_jsonl: Path,
    resume: bool = True,
    check_gpu_preflight: bool = True,
) -> dict[str, Any]:
    """Execute paired def2-TZVP and def2-QZVP runs on ALKBDE10, W4-11*, and SIE4x4."""
    from pyscf import gto

    if check_gpu_preflight:
        preflight_gpu_check()

    cache = load_merged_converged_cache([out_jsonl]) if resume else {}
    n_ran = 0
    n_cached = 0
    n_failed = 0
    t0 = time.perf_counter()

    for sub, w4c in DUAL_BASIS_SPECS:
        _, species = load_gmtkn55_subset_defs(gmtkn_root, sub, w4_canary=w4c)
        for bas in ("def2-tzvp", "def2-qzvp"):
            for sp in species:
                mdir = Path(gmtkn_root) / sub / sp
                lines = (mdir / "struc.xyz").read_text(encoding="utf-8").splitlines()
                nat = int(lines[0].strip())
                atom_str = "\n".join(lines[2 : 2 + nat])
                chg = int((mdir / ".CHRG").read_text().strip()) if (mdir / ".CHRG").is_file() else 0
                uhf = int((mdir / ".UHF").read_text().strip()) if (mdir / ".UHF").is_file() else 0
                mol = None
                for pname, cfg in preset_specs:
                    key = f"{pname}|{sub}|{bas}|{sp}"
                    if resume and key in cache:
                        n_cached += 1
                        continue
                    if mol is None:
                        mol = gto.M(atom=atom_str, basis=bas, charge=chg, spin=uhf, unit="Angstrom", max_memory=48000, verbose=0)
                    rec = _run_species_robust_ri(mol, pname, cfg)
                    n_ran += 1
                    if rec.get("converged"):
                        cache[key] = rec
                    else:
                        n_failed += 1
                    append_jsonl_record(
                        out_jsonl,
                        {
                            "key": key,
                            "preset": pname,
                            "subset": sub,
                            "basis": bas,
                            "species": sp,
                            "timestamps": now_timestamps(),
                            "rec": rec,
                        },
                    )
    return {
        "n_ran": n_ran,
        "n_cached": n_cached,
        "n_failed": n_failed,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def score_dual_basis_jsonls(
    gmtkn_root: str | Path,
    jsonl_paths: list[Path],
    presets: list[str],
    *,
    preset_aliases: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Score paired def2-TZVP, def2-QZVP, and [T,Q] CBS accuracy + shift decomposition."""
    conv = load_merged_converged_cache(jsonl_paths, preset_aliases=preset_aliases)
    subsets_out: dict[str, Any] = {}
    co_n2: dict[str, Any] = {}

    def _stats(arr: list[float]) -> dict[str, float | None]:
        if not arr:
            return {"mae": None, "mse": None, "rmse": None, "max_abs": None}
        a = np.asarray(arr, dtype=np.float64)
        return {
            "mae": round(float(np.mean(np.abs(a))), 3),
            "mse": round(float(np.mean(a)), 3),
            "rmse": round(float(np.sqrt(np.mean(a * a))), 3),
            "max_abs": round(float(np.max(np.abs(a))), 3),
        }

    for sub, w4c in DUAL_BASIS_SPECS:
        rxns, _ = load_gmtkn55_subset_defs(gmtkn_root, sub, w4_canary=w4c)
        gate = V8_M2_DUAL_BASIS_GATES[sub]
        sub_out: dict[str, Any] = {}
        for pname in presets:
            tz_e, qz_e, nv_e, h3_e = [], [], [], []
            dt, ds, dd, do = [], [], [], []
            n_excl = 0
            per_rxn = []
            for rx in rxns:
                acc = {k: 0.0 for k in ("e_tot_tz", "e_tot_qz", "e_tot_cbs_nv2011", "e_tot_cbs_qzscf_helg3",
                                        "d_tot_q_minus_t", "d_scf_q_minus_t", "d_dyson_q_minus_t", "d_corr_other_q_minus_t")}
                ok = True
                for sp, cf in zip(rx["species"], rx["coefs"]):
                    rt = conv.get(f"{pname}|{sub}|def2-tzvp|{sp}")
                    rq = conv.get(f"{pname}|{sub}|def2-qzvp|{sp}")
                    if not (rt and rq and rt.get("converged") and rq.get("converged")):
                        ok = False
                        break
                    c = extrapolate_cbs_tq(rt, rq)
                    for k in acc:
                        acc[k] += float(cf) * c[k]
                if not ok:
                    n_excl += 1
                    continue
                ref = float(rx["ref_kcal"])
                et = acc["e_tot_tz"] * KCAL_PER_HA - ref
                eq = acc["e_tot_qz"] * KCAL_PER_HA - ref
                en = acc["e_tot_cbs_nv2011"] * KCAL_PER_HA - ref
                eh = acc["e_tot_cbs_qzscf_helg3"] * KCAL_PER_HA - ref
                tz_e.append(et)
                qz_e.append(eq)
                nv_e.append(en)
                h3_e.append(eh)
                dt.append(acc["d_tot_q_minus_t"] * KCAL_PER_HA)
                ds.append(acc["d_scf_q_minus_t"] * KCAL_PER_HA)
                dd.append(acc["d_dyson_q_minus_t"] * KCAL_PER_HA)
                do.append(acc["d_corr_other_q_minus_t"] * KCAL_PER_HA)
                row = {
                    "index": rx["index"],
                    "label": rx["label"],
                    "ref_kcal": ref,
                    "err_tzvp": round(et, 3),
                    "err_qzvp": round(eq, 3),
                    "err_cbs_nv2011": round(en, 3),
                    "err_cbs_helg3": round(eh, 3),
                    "shift_q_minus_t": round(acc["d_tot_q_minus_t"] * KCAL_PER_HA, 3),
                    "shift_scf": round(acc["d_scf_q_minus_t"] * KCAL_PER_HA, 3),
                    "shift_dyson": round(acc["d_dyson_q_minus_t"] * KCAL_PER_HA, 3),
                    "shift_corr_other": round(acc["d_corr_other_q_minus_t"] * KCAL_PER_HA, 3),
                }
                per_rxn.append(row)
                if sub == "W4-11" and (set(rx["species"]) == {"co", "c", "o"} or set(rx["species"]) == {"n2", "n"}):
                    tag = "CO" if "co" in rx["species"] else "N2"
                    co_n2.setdefault(tag, {})[pname] = row

            st_tz = _stats(tz_e)
            st_qz = _stats(qz_e)
            pass_tz = (n_excl == 0) and (st_tz["mae"] is not None) and (st_tz["mae"] <= gate["tzvp_mae_max"])
            pass_qz = (n_excl == 0) and (st_qz["mae"] is not None) and (st_qz["mae"] <= gate["qzvp_mae_max"])
            sub_out[pname] = {
                "n_scored": len(tz_e),
                "n_total": len(rxns),
                "n_excluded": n_excl,
                "def2_tzvp": st_tz,
                "def2_qzvp": st_qz,
                "cbs_nv2011": _stats(nv_e),
                "cbs_qzscf_helg3": _stats(h3_e),
                "mean_shift_q_minus_t_kcal": {
                    "total": round(float(np.mean(dt)), 3) if dt else None,
                    "e_scf": round(float(np.mean(ds)), 3) if ds else None,
                    "e_c_dyson": round(float(np.mean(dd)), 3) if dd else None,
                    "e_corr_other": round(float(np.mean(do)), 3) if do else None,
                },
                "gate_thresholds": gate,
                "pass_tzvp_gate": pass_tz,
                "pass_qzvp_gate": pass_qz,
                "pass_dual_basis_gate": pass_tz and pass_qz,
                "per_rxn": per_rxn,
            }
        subsets_out[sub] = sub_out

    return {"subsets": subsets_out, "diatomics_co_n2": co_n2}


# ---------------------------------------------------------------------------
# 2. Subset-Clustered Paired Bootstrap on GMTKN55 WTMAD-2 (K=15) + 5 Families
# ---------------------------------------------------------------------------
def paired_wtmad2_bootstrap(
    subset_rows: dict[str, list[dict[str, Any]]],
    subset_weights: dict[str, float],
    *,
    equal_subset_weight: bool = False,
    n_boot: int = 10000,
    seed: int = 20261215,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Deterministic subset-clustered paired bootstrap on GMTKN55 WTMAD-2.

    Standard Goerigk et al. (PCCP 19, 32184 (2017)) WTMAD-2 across subsets ``s in S``:
      WTMAD-2 = (1 / sum_s N_s) * sum_s N_s * w_s * MAD_s,  where w_s = 56.84 / mean(|ref_s|).
    When ``equal_subset_weight=True``, each subset contributes weight 1/K instead of N_s / sum N_s.

    Resampling unit is the **entire subset** (K=len(S) clusters), preventing large subsets
    with shared atoms (e.g. W4-11-holdout, 116 reactions sharing H/C/N/O/F) from dominating
    the bootstrap variance or producing false-positive significance.
    """
    excluded: list[dict[str, Any]] = []
    valid_subsets: list[str] = []
    c_n: list[float] = []
    c_wsum_ctrl: list[float] = []
    c_wsum_cand: list[float] = []
    per_sub_wtmad_ctrl: dict[str, float] = {}
    per_sub_wtmad_cand: dict[str, float] = {}

    for skey in sorted(subset_rows.keys()):
        w_s = float(subset_weights[skey])
        valid_c: list[float] = []
        valid_k: list[float] = []
        for rec in subset_rows[skey]:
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
                    "subset": skey,
                    "converged_control": c_ok,
                    "converged_candidate": k_ok,
                })
                continue
            valid_c.append(abs(float(ec)))
            valid_k.append(abs(float(ek)))

        if not valid_c:
            continue
        valid_subsets.append(skey)
        mad_c = float(np.mean(valid_c))
        mad_k = float(np.mean(valid_k))
        per_sub_wtmad_ctrl[skey] = w_s * mad_c
        per_sub_wtmad_cand[skey] = w_s * mad_k
        if equal_subset_weight:
            c_n.append(1.0)
            c_wsum_ctrl.append(w_s * mad_c)
            c_wsum_cand.append(w_s * mad_k)
        else:
            c_n.append(float(len(valid_c)))
            c_wsum_ctrl.append(w_s * float(np.sum(valid_c)))
            c_wsum_cand.append(w_s * float(np.sum(valid_k)))

    k_clusters = len(valid_subsets)
    if k_clusters == 0:
        return {
            "n_subsets": 0,
            "n_items": 0,
            "n_excluded": len(excluded),
            "excluded": excluded,
            "error": "no valid paired converged subsets",
        }

    arr_n = np.asarray(c_n, dtype=np.float64)
    arr_c = np.asarray(c_wsum_ctrl, dtype=np.float64)
    arr_k = np.asarray(c_wsum_cand, dtype=np.float64)

    n_items = sum(
        sum(1 for r in subset_rows[s] if r.get("converged_control", True) and r.get("converged_candidate", True)
            and isinstance(r.get("err_control"), (int, float)) and math.isfinite(r["err_control"])
            and isinstance(r.get("err_candidate"), (int, float)) and math.isfinite(r["err_candidate"]))
        for s in valid_subsets
    )
    wtmad_ctrl = float(arr_c.sum() / arr_n.sum())
    wtmad_cand = float(arr_k.sum() / arr_n.sum())
    delta_wtmad = wtmad_cand - wtmad_ctrl

    sub_diffs = np.asarray([per_sub_wtmad_cand[s] - per_sub_wtmad_ctrl[s] for s in valid_subsets], dtype=np.float64)
    n_imp = int(np.sum(sub_diffs < -1e-12))
    n_wrs = int(np.sum(sub_diffs > 1e-12))
    n_tie = k_clusters - n_imp - n_wrs

    rng = np.random.default_rng(int(seed))
    boot_delta = np.empty(int(n_boot), dtype=np.float64)
    chunk = 2000
    for start in range(0, int(n_boot), chunk):
        m = min(chunk, int(n_boot) - start)
        idx = rng.integers(0, k_clusters, size=(m, k_clusters))
        denom = arr_n[idx].sum(axis=1)
        boot_delta[start : start + m] = (arr_k[idx].sum(axis=1) - arr_c[idx].sum(axis=1)) / denom

    q_lo, q_hi = 100.0 * (0.5 * alpha), 100.0 * (1.0 - 0.5 * alpha)
    ci95 = [float(np.percentile(boot_delta, q_lo)), float(np.percentile(boot_delta, q_hi))]
    p_non_improve = float(np.mean(boot_delta >= 0.0))

    return {
        "weighting": "equal_subset_wtmad2" if equal_subset_weight else "goerigk_wtmad2",
        "n_subsets": k_clusters,
        "n_clusters": k_clusters,
        "n_items": int(n_items),
        "n_excluded": len(excluded),
        "excluded": excluded,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "alpha": float(alpha),
        "wtmad2_control": round(wtmad_ctrl, 4),
        "wtmad2_candidate": round(wtmad_cand, 4),
        "delta_wtmad2": round(delta_wtmad, 4),
        "delta_wtmad2_pct": round(100.0 * delta_wtmad / max(wtmad_ctrl, 1e-12), 2),
        "delta_wtmad2_ci95": [round(ci95[0], 4), round(ci95[1], 4)],
        "delta_wtmad2_boot_se": round(float(np.std(boot_delta, ddof=1)), 4),
        "p_value_candidate_not_better": round(p_non_improve, 5),
        "significant_improvement_ci95": bool(ci95[1] < 0.0),
        "significant_regression_ci95": bool(ci95[0] > 0.0),
        "subsets_improved": n_imp,
        "subsets_worsened": n_wrs,
        "subsets_tied": n_tie,
    }


def score_blind_gmtkn55_15(
    gmtkn_root: str | Path,
    jsonl_paths: list[Path],
    *,
    control_preset: str = "v7_2",
    candidate_preset: str = "v8",
    subset_keys: tuple[str, ...] = ALL_15_HOLDOUT_SUBSETS,
    preset_aliases: dict[str, str] | None = None,
    n_boot: int = 10000,
    seed: int = 20261215,
) -> dict[str, Any]:
    """Score all 15 strictly disjoint GMTKN55 blind holdouts with WTMAD-2 subset-clustered bootstrap."""
    disjoint = verify_holdout_disjointness(gmtkn_root)
    if not disjoint["strictly_disjoint"]:
        raise ValueError(f"Holdout disjointness check failed: {disjoint['violations']}")

    conv = load_merged_converged_cache(jsonl_paths, preset_aliases=preset_aliases)
    subset_rows: dict[str, list[dict[str, Any]]] = {}
    subset_weights: dict[str, float] = {}
    family_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    family_sub_rows: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(dict)
    all_rows_rxn: list[dict[str, Any]] = []
    m6_rows_rxn: list[dict[str, Any]] = []

    for skey in subset_keys:
        spec = HOLDOUT_GMTKN55_SPECS[skey]
        bas = spec["basis"]
        fam = spec["family"]
        rxns, _ = load_holdout_gmtkn55_reactions(gmtkn_root, skey)
        mean_abs_ref = float(np.mean([abs(float(r["ref_kcal"])) for r in rxns]))
        subset_weights[skey] = WTMAD2_REF_SCALE / mean_abs_ref

        rows: list[dict[str, Any]] = []
        for rx in rxns:
            def _eval_rx(pname: str):
                tot = 0.0
                for sp, cf in zip(rx["species"], rx["coefs"]):
                    rec = conv.get(f"{pname}|HOLDOUT_{skey}|{bas}|{sp}")
                    if rec is None or not rec.get("converged"):
                        return None, False
                    tot += float(cf) * float(rec["e_tot"])
                return tot * KCAL_PER_HA, True

            vc, okc = _eval_rx(control_preset)
            vk, okk = _eval_rx(candidate_preset)
            ref = float(rx["ref_kcal"])
            row = {
                "id": f"HO_{skey}:rxn_{rx['index']}",
                "cluster": f"{skey}:rxn_{rx['index']}",
                "subset": skey,
                "family": fam,
                "err_control": (vc - ref) if okc else None,
                "err_candidate": (vk - ref) if okk else None,
                "converged_control": okc,
                "converged_candidate": okk,
            }
            rows.append(row)
            family_rows[fam].append(row)
            all_rows_rxn.append(row)
            if skey in M6_8_SUBSETS:
                m6_rows_rxn.append(row)

        subset_rows[skey] = rows
        family_sub_rows[fam][skey] = rows

    per_subset: dict[str, Any] = {}
    for skey in subset_keys:
        sc = paired_cluster_bootstrap(subset_rows[skey], n_boot=n_boot, seed=seed)
        sc["family"] = HOLDOUT_GMTKN55_SPECS[skey]["family"]
        sc["basis"] = HOLDOUT_GMTKN55_SPECS[skey]["basis"]
        sc["wtmad2_weight"] = round(subset_weights[skey], 4)
        if skey == "W4-11-holdout":
            sc["statistical_note"] = "Reactions share H/C/N/O/F atomic energies; use global K=15 WTMAD-2 for inference."
        per_subset[skey] = sc

    per_family: dict[str, Any] = {}
    for fam in sorted(family_rows.keys()):
        fam_mae = paired_cluster_bootstrap(family_rows[fam], n_boot=n_boot, seed=seed)
        fam_wtmad2 = paired_wtmad2_bootstrap(
            family_sub_rows[fam], subset_weights, equal_subset_weight=False, n_boot=n_boot, seed=seed
        )
        per_family[fam] = {
            "subsets": sorted(family_sub_rows[fam].keys()),
            "raw_mae_rxn_boot": fam_mae,
            "wtmad2_subset_boot": fam_wtmad2,
        }

    global_wtmad2 = paired_wtmad2_bootstrap(subset_rows, subset_weights, equal_subset_weight=False, n_boot=n_boot, seed=seed)
    global_eq_wtmad2 = paired_wtmad2_bootstrap(subset_rows, subset_weights, equal_subset_weight=True, n_boot=n_boot, seed=seed)
    pooled_raw = paired_cluster_bootstrap(all_rows_rxn, n_boot=n_boot, seed=seed)
    m6_raw = paired_cluster_bootstrap(m6_rows_rxn, n_boot=n_boot, seed=seed) if m6_rows_rxn else None

    regressed_families = [
        fam for fam, d in per_family.items()
        if d["raw_mae_rxn_boot"].get("significant_regression_ci95")
    ]
    total_excluded = int(global_wtmad2.get("n_excluded", 0))

    return {
        "control": control_preset,
        "candidate": candidate_preset,
        "strictly_disjoint": True,
        "n_subsets": len(subset_keys),
        "global_wtmad2_k15": global_wtmad2,
        "global_equal_subset_wtmad2": global_eq_wtmad2,
        "pooled_raw_mae_all": pooled_raw,
        "m6_8_continuity_raw_mae": m6_raw,
        "families": per_family,
        "subsets": per_subset,
        "gate_summary": {
            "zero_exclusions": total_excluded == 0,
            "n_excluded": total_excluded,
            "wtmad2_significant_win_ci95": bool(global_wtmad2.get("significant_improvement_ci95")),
            "wtmad2_p_one_sided": global_wtmad2.get("p_value_candidate_not_better"),
            "regressed_families_ci95": regressed_families,
            "pass_blind_gmtkn55_gate": (
                total_excluded == 0
                and bool(global_wtmad2.get("significant_improvement_ci95"))
                and len(regressed_families) == 0
            ),
        },
    }


def score_single_preset_gmtkn55_15(
    gmtkn_root: str | Path,
    jsonl_paths: list[Path],
    preset: str,
    *,
    subset_keys: tuple[str, ...] = ALL_15_HOLDOUT_SUBSETS,
    preset_aliases: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Compute exact 15-subset baseline MAE, MSE, RMSE, and WTMAD-2 for a single preset (e.g. 0ac190d v7_2)."""
    paired = score_blind_gmtkn55_15(
        gmtkn_root,
        jsonl_paths,
        control_preset=preset,
        candidate_preset=preset,
        subset_keys=subset_keys,
        preset_aliases=preset_aliases,
        n_boot=200,
    )
    out_subs = {}
    for skey in subset_keys:
        sc = paired["subsets"][skey]
        out_subs[skey] = {
            "family": sc["family"],
            "basis": sc["basis"],
            "n_items": sc["n_items"],
            "n_excluded": sc["n_excluded"],
            "wtmad2_weight": sc["wtmad2_weight"],
            "mae": sc["mae_control"],
            "mse": sc["mse_control"],
            "rmse": sc["rmse_control"],
        }
    return {
        "preset": preset,
        "n_subsets": len(subset_keys),
        "n_items": paired["global_wtmad2_k15"]["n_items"],
        "n_excluded": paired["global_wtmad2_k15"]["n_excluded"],
        "goerigk_wtmad2": paired["global_wtmad2_k15"]["wtmad2_control"],
        "equal_subset_wtmad2": paired["global_equal_subset_wtmad2"]["wtmad2_control"],
        "pooled_raw_mae_all15": paired["pooled_raw_mae_all"]["mae_control"],
        "m6_8_raw_mae": paired["m6_8_continuity_raw_mae"]["mae_control"] if paired["m6_8_continuity_raw_mae"] else None,
        "families": {
            fam: {
                "n_items": d["raw_mae_rxn_boot"]["n_items"],
                "raw_mae": d["raw_mae_rxn_boot"]["mae_control"],
                "wtmad2": d["wtmad2_subset_boot"]["wtmad2_control"],
            }
            for fam, d in paired["families"].items()
        },
        "subsets": out_subs,
    }


# ---------------------------------------------------------------------------
# 3. Unified TenXC v8 Promotion Rule Evaluator (M2 + M4 Blind Gates)
# ---------------------------------------------------------------------------
def evaluate_v8_promotion(
    *,
    dual_basis_report: dict[str, Any] | None = None,
    blind_gmtkn55_report: dict[str, Any] | None = None,
    blind_tm_report: dict[str, Any] | None = None,
    blind_nmr_report: dict[str, Any] | None = None,
    candidate_preset: str = "v8",
) -> dict[str, Any]:
    """Evaluate TenXC v8 flagship promotion gates across Dual-Basis + all 3 Blind Holdout suites."""
    checks: dict[str, bool | None] = {}
    blockers: list[str] = []

    if dual_basis_report is not None:
        all_db = True
        for sub in ("ALKBDE10", "W4-11", "SIE4x4"):
            sd = dual_basis_report.get("subsets", {}).get(sub, {}).get(candidate_preset)
            ok = bool(sd and sd.get("pass_dual_basis_gate"))
            checks[f"dual_basis_{sub}"] = ok
            if not ok:
                all_db = False
                blockers.append(f"Dual-basis gate failed for {sub} ({candidate_preset})")
        checks["dual_basis_all"] = all_db

    if blind_gmtkn55_report is not None:
        gs = blind_gmtkn55_report.get("gate_summary", {})
        ok_g = bool(gs.get("pass_blind_gmtkn55_gate"))
        checks["blind_gmtkn55_15"] = ok_g
        if not ok_g:
            blockers.append(f"Blind GMTKN55-15 gate failed: {gs}")

    if blind_tm_report is not None:
        tm = blind_tm_report.get("tm_holdout", blind_tm_report)
        ok_tm = (
            tm.get("n_excluded", 1) == 0
            and tm.get("mae_candidate") is not None
            and float(tm["mae_candidate"]) <= V8_M4_TINY_PANEL_GATES["tm_holdout_mae_max"]
            and not bool(tm.get("significant_regression_ci95"))
        )
        checks["blind_tm_5"] = ok_tm
        if not ok_tm:
            blockers.append(
                f"Blind 3d-TM gate failed: MAE={tm.get('mae_candidate')} (need <= {V8_M4_TINY_PANEL_GATES['tm_holdout_mae_max']}), excl={tm.get('n_excluded')}"
            )

    if blind_nmr_report is not None:
        hn = blind_nmr_report.get("heavy_nuclei", {})
        pn = blind_nmr_report.get("proton_1H", {})
        ok_nmr = (
            hn.get("n_excluded", 1) == 0
            and pn.get("n_excluded", 1) == 0
            and hn.get("mae_candidate") is not None
            and float(hn["mae_candidate"]) <= V8_M4_TINY_PANEL_GATES["heavy_nmr_non_reg_mae_max"]
            and not bool(hn.get("significant_regression_ci95"))
            and pn.get("mae_candidate") is not None
            and float(pn["mae_candidate"]) <= V8_M4_TINY_PANEL_GATES["proton_nmr_mae_max"]
        )
        checks["blind_nmr_heavy_non_regression"] = ok_nmr
        checks["blind_nmr_heavy_stretch_6_50"] = bool(
            ok_nmr and float(hn["mae_candidate"]) <= V8_M4_TINY_PANEL_GATES["heavy_nmr_stretch_mae_max"]
        )
        if not ok_nmr:
            blockers.append(
                f"Blind Heavy NMR non-regression failed: heavy={hn.get('mae_candidate')}, 1H={pn.get('mae_candidate')}, excl={hn.get('n_excluded')}"
            )

    required_keys = [k for k in ("dual_basis_all", "blind_gmtkn55_15", "blind_tm_5", "blind_nmr_heavy_non_regression") if k in checks]
    promote = bool(required_keys) and all(checks[k] is True for k in required_keys)
    return {
        "candidate": candidate_preset,
        "checks": checks,
        "promote_v8_flagship": promote,
        "blockers": blockers,
    }


def run_blind_gmtkn55_suite(
    gmtkn_root: str | Path,
    preset_specs: list[tuple[str, dict[str, Any]]],
    *,
    out_jsonl: Path,
    subset_keys: tuple[str, ...] = ALL_15_HOLDOUT_SUBSETS,
    resume: bool = True,
    check_gpu_preflight: bool = True,
) -> dict[str, Any]:
    """Execute any/all of the 15 strictly disjoint GMTKN55 holdouts under exact RI with robust recovery."""
    from pyscf import gto

    disjoint = verify_holdout_disjointness(gmtkn_root)
    if not disjoint["strictly_disjoint"]:
        raise ValueError(f"Holdout disjointness check failed: {disjoint['violations']}")
    if check_gpu_preflight:
        preflight_gpu_check()

    cache = load_merged_converged_cache([out_jsonl]) if resume else {}
    t0 = time.perf_counter()
    summary: dict[str, Any] = {}

    for pname, cfg in preset_specs:
        for skey in subset_keys:
            spec = HOLDOUT_GMTKN55_SPECS[skey]
            raw_sub = spec["raw_subset"]
            bas = spec["basis"]
            _, species = load_holdout_gmtkn55_reactions(gmtkn_root, skey)
            n_ran = n_cached = n_fail = 0
            ts = time.perf_counter()
            for sp in species:
                key = f"{pname}|HOLDOUT_{skey}|{bas}|{sp}"
                if resume and key in cache:
                    n_cached += 1
                    continue
                mdir = Path(gmtkn_root) / raw_sub / sp
                lines = (mdir / "struc.xyz").read_text(encoding="utf-8").splitlines()
                nat = int(lines[0].strip())
                atom_str = "\n".join(lines[2 : 2 + nat])
                chg = int((mdir / ".CHRG").read_text().strip()) if (mdir / ".CHRG").is_file() else 0
                uhf = int((mdir / ".UHF").read_text().strip()) if (mdir / ".UHF").is_file() else 0
                mol = gto.M(atom=atom_str, basis=bas, charge=chg, spin=uhf, unit="Angstrom", max_memory=48000, verbose=0)
                rec = _run_species_robust_ri(mol, pname, cfg)
                n_ran += 1
                if rec.get("converged"):
                    cache[key] = rec
                else:
                    n_fail += 1
                append_jsonl_record(
                    out_jsonl,
                    {
                        "key": key,
                        "preset": pname,
                        "subset": skey,
                        "basis": bas,
                        "species": sp,
                        "timestamps": now_timestamps(),
                        "rec": rec,
                    },
                )
            summary[f"{pname}:{skey}"] = {
                "n_species": len(species),
                "n_ran": n_ran,
                "n_cached": n_cached,
                "n_failed": n_fail,
                "wall_s": round(time.perf_counter() - ts, 2),
            }
            print(f"[BLIND15] {pname} {skey}: ran={n_ran} cached={n_cached} fail={n_fail} ({summary[f'{pname}:{skey}']['wall_s']}s)", flush=True)
    return {"total_wall_s": round(time.perf_counter() - t0, 2), "runs": summary}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="TenXC v8 Dual-Basis & 15-Subset WTMAD-2 Governance Harness")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_db = sub.add_parser("run-dual-basis", help="Run paired TZVP+QZVP ALKBDE10, W4-11*, SIE4x4")
    p_db.add_argument("--gmtkn-root", default="/mnt/homes/zwingel/loupdft/gmtkn55")
    p_db.add_argument("--presets", default="v7_2")
    p_db.add_argument("--candidate-json", default="")
    p_db.add_argument("--out-jsonl", required=True)
    p_db.add_argument("--out-json", default="")
    p_db.add_argument("--no-resume", action="store_true")
    p_db.add_argument("--no-preflight", action="store_true")

    p_b15 = sub.add_parser("run-blind15", help="Run any/all 15 strictly disjoint GMTKN55 holdouts under exact RI")
    p_b15.add_argument("--gmtkn-root", default="/mnt/homes/zwingel/loupdft/gmtkn55")
    p_b15.add_argument("--presets", default="v7_2")
    p_b15.add_argument("--candidate-json", default="")
    p_b15.add_argument("--subsets", default=",".join(ALL_15_HOLDOUT_SUBSETS))
    p_b15.add_argument("--out-jsonl", required=True)
    p_b15.add_argument("--out-json", default="")
    p_b15.add_argument("--no-resume", action="store_true")
    p_b15.add_argument("--no-preflight", action="store_true")

    p_sdb = sub.add_parser("score-dual-basis", help="Score dual-basis JSONL(s) with TZVP/QZVP/CBS-NV")
    p_sdb.add_argument("--gmtkn-root", default="/mnt/homes/zwingel/loupdft/gmtkn55")
    p_sdb.add_argument("--jsonls", nargs="+", required=True)
    p_sdb.add_argument("--presets", required=True)
    p_sdb.add_argument("--out-json", default="")

    p_sg = sub.add_parser("score-blind15", help="Score 15-subset GMTKN55 WTMAD-2 (single or paired)")
    p_sg.add_argument("--gmtkn-root", default="/mnt/homes/zwingel/loupdft/gmtkn55")
    p_sg.add_argument("--jsonls", nargs="+", required=True)
    p_sg.add_argument("--control", default="v7_2")
    p_sg.add_argument("--candidate", default="")
    p_sg.add_argument("--aliases", default="v7_1=v7_2,B_rd100_tm=v7_2_tm", help="Comma-separated old=new preset aliases")
    p_sg.add_argument("--n-boot", type=int, default=10000)
    p_sg.add_argument("--seed", type=int, default=20261215)
    p_sg.add_argument("--out-json", default="")

    args = ap.parse_args(argv)
    aliases: dict[str, str] = {}
    if getattr(args, "aliases", ""):
        for tok in args.aliases.split(","):
            if "=" in tok:
                k, v = tok.split("=", 1)
                aliases[k.strip()] = v.strip()

    if args.cmd == "run-dual-basis":
        specs: list[tuple[str, dict[str, Any]]] = [(p.strip(), {}) for p in args.presets.split(",") if p.strip()]
        if args.candidate_json:
            for cname, cfg in json.loads(Path(args.candidate_json).read_text(encoding="utf-8")).items():
                specs.append((str(cname), dict(cfg)))
        out_jsonl = Path(args.out_jsonl)
        run_info = run_dual_basis_suite(
            args.gmtkn_root, specs, out_jsonl=out_jsonl,
            resume=(not args.no_resume), check_gpu_preflight=(not args.no_preflight),
        )
        scored = score_dual_basis_jsonls(args.gmtkn_root, [out_jsonl], [p for p, _ in specs])
        rep = {"timestamps": now_timestamps(), "environment": collect_environment_metadata(), "run": run_info, "dual_basis": scored}
    elif args.cmd == "run-blind15":
        specs = [(p.strip(), {}) for p in args.presets.split(",") if p.strip()]
        if args.candidate_json:
            for cname, cfg in json.loads(Path(args.candidate_json).read_text(encoding="utf-8")).items():
                specs.append((str(cname), dict(cfg)))
        skeys = tuple(s.strip() for s in args.subsets.split(",") if s.strip())
        out_jsonl = Path(args.out_jsonl)
        run_info = run_blind_gmtkn55_suite(
            args.gmtkn_root, specs, out_jsonl=out_jsonl, subset_keys=skeys,
            resume=(not args.no_resume), check_gpu_preflight=(not args.no_preflight),
        )
        rep = {"timestamps": now_timestamps(), "environment": collect_environment_metadata(), "run": run_info}
    elif args.cmd == "score-dual-basis":
        plist = [p.strip() for p in args.presets.split(",") if p.strip()]
        rep = {
            "timestamps": now_timestamps(),
            "dual_basis": score_dual_basis_jsonls(args.gmtkn_root, [Path(x) for x in args.jsonls], plist),
        }
    elif args.cmd == "score-blind15":
        paths = [Path(x) for x in args.jsonls]
        if args.candidate:
            rep = score_blind_gmtkn55_15(
                args.gmtkn_root, paths, control_preset=args.control, candidate_preset=args.candidate,
                preset_aliases=aliases, n_boot=args.n_boot, seed=args.seed,
            )
        else:
            rep = score_single_preset_gmtkn55_15(
                args.gmtkn_root, paths, preset=args.control, preset_aliases=aliases,
            )
    else:
        raise ValueError(args.cmd)

    txt = json.dumps(rep, indent=2)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(txt + "\n", encoding="utf-8")
        print(f"Wrote report to {args.out_json}")
    else:
        print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
