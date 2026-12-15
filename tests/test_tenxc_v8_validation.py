"""Unit tests for TenXC v8 validation infrastructure, bug fixes, dual-basis CBS, and WTMAD-2 governance.

Covers:
  1. Fail-closed preset dispatch in v72_holdout_suite & v72_spin_protocol (v7_2, v7_2_tm, unknown rejection)
  2. Duplicate .res label cluster-collapse fix (rxn_<index> IDs & clusters)
  3. Exact [T,Q] CBS extrapolation (Neese-Valeev 2011 + Helgaker X^-3) immune to unscaled e_c_mr_os
  4. Order-independent multi-shard JSONL merger with preset aliasing & lowest-e_scf resolution
  5. Subset-clustered (K=15) paired WTMAD-2 bootstrap math, scale-domination immunity, & power checks
  6. Unified TenXC v8 promotion gate evaluator (dual-basis + blind GMTKN55-15 + 3d-TM + Heavy NMR)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
for _p in (str(ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v72_holdout_suite as hs
import v72_spin_protocol as sp
import v8_validation_harness as vh


# ---------------------------------------------------------------------------
# 1. Fail-Closed Preset Dispatch & Duplicate .res Label Fixes
# ---------------------------------------------------------------------------
def test_preset_dispatch_v72_and_fail_closed():
    """v7_2 and v7_2_tm must dispatch to true presets, and unknown empty-cfg names must raise ValueError."""
    from pyscf import gto

    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
    common = dict(grid_level=1, dyson_grid_level=1, nomega=8, use_thc=False)

    tx72 = hs._build_tenxc_for_preset(mol, "v7_2", {}, common=common)
    assert tx72.a_sr == pytest.approx(0.35)
    assert tx72.omega_x == pytest.approx(0.40)
    assert tx72.mr_mode == "diff"
    assert tx72.use_thc == "off"

    tx72_tm = hs._build_tenxc_for_preset(mol, "v7_2_tm", {}, common=common)
    assert tx72_tm.a_sr == pytest.approx(0.25)
    assert tx72_tm.omega_x == pytest.approx(0.38)
    assert tx72_tm.mr_mode == "ring_diff"
    assert tx72_tm.c_mr_os == pytest.approx(1.0)

    # Unknown preset with empty cfg MUST fail closed (never silently fall back to v7_0!)
    with pytest.raises(ValueError, match="Unknown preset"):
        hs._build_tenxc_for_preset(mol, "v7_2_typo", {}, common=common)

    tx_spin_72 = sp._make_tenxc_v7(mol, "v7_2", {}, level_shift=0.0, max_cycle=20)
    assert tx_spin_72.a_sr == pytest.approx(0.35)
    assert tx_spin_72.use_thc == "off"

    tx_spin_tm = sp._make_tenxc_v7(mol, "v7_2_tm", {}, level_shift=0.0, max_cycle=20)
    assert tx_spin_tm.mr_mode == "ring_diff"

    with pytest.raises(ValueError, match="Unknown preset"):
        sp._make_tenxc_v7(mol, "nonexistent_preset", {}, level_shift=0.0, max_cycle=20)

    specs = sp._preset_specs(["v7_2", "v7_2_tm", "v8"], extra_cfg={"v8_cand": {"a_sr": 0.30}})
    assert [name for name, _ in specs] == ["v7_2", "v7_2_tm", "v8"]
    specs_extra = sp._preset_specs(["v7_2", "v8_cand"], extra_cfg={"v8_cand": {"a_sr": 0.30}})
    assert specs_extra[1] == ("v8_cand", {"a_sr": 0.30})


def test_duplicate_res_labels_do_not_collapse_clusters(tmp_path: Path):
    """Subsets with repeated .res labels (like RG18 / BHDIV10) must preserve distinct rxn_<index> clusters."""
    rg_dir = tmp_path / "RG18"
    rg_dir.mkdir()
    # Two reactions sharing the exact same trailing label token "dup_lbl"
    (rg_dir / ".res").write_text(
        "\n".join([
            "$tmer a/ b/ x -1 1 $w 0.50 1 1 dup_lbl",
            "$tmer c/ d/ x -1 1 $w 0.60 1 1 dup_lbl",
            "$tmer e/ f/ x -1 1 $w 0.70 1 1 dup_lbl",
        ]) + "\n",
        encoding="utf-8",
    )
    rxns, _ = hs.load_holdout_gmtkn55_reactions(tmp_path, "RG18")
    assert len(rxns) == 3
    cluster_ids = [r["cluster_id"] for r in rxns]
    assert len(set(cluster_ids)) == 3
    assert cluster_ids == ["RG18:rxn_1", "RG18:rxn_2", "RG18:rxn_3"]

    # Also verify score_holdout_gmtkn55_jsonl keeps 3 distinct clusters
    jsonl = tmp_path / "rg18.jsonl"
    rows = []
    for spn, e in (("a", -1.0), ("b", -1.0 + 0.55 / vh.KCAL_PER_HA),
                   ("c", -2.0), ("d", -2.0 + 0.62 / vh.KCAL_PER_HA),
                   ("e", -3.0), ("f", -3.0 + 0.71 / vh.KCAL_PER_HA)):
        for p in ("v7_2", "cand"):
            rows.append({"key": f"{p}|HOLDOUT_RG18|def2-tzvp|{spn}", "rec": {"converged": True, "e_scf": e, "e_tot": e}})
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    scored = hs.score_holdout_gmtkn55_jsonl(tmp_path, jsonl, ["RG18"], control_preset="v7_2", candidate_preset="cand", n_boot=200)
    assert scored["subsets"]["RG18"]["n_items"] == 3
    assert scored["subsets"]["RG18"]["n_clusters"] == 3


# ---------------------------------------------------------------------------
# 2. Exact [T,Q] CBS Extrapolation (Immune to Unscaled e_c_mr_os)
# ---------------------------------------------------------------------------
def test_extrapolate_cbs_tq_exact_and_unscaled_mros_safe():
    """CBS must use e_corr = e_tot - e_scf so unscaled e_c_mr_os (c_mr_os != 1) never corrupts CBS."""
    # Synthetic species where c_mr_os = 0.65: e_tot = e_scf + e_c_dyson + 0.65 * e_c_mr_os
    es_t, ed_t, emr_unscaled_t = -100.000, -0.050, -0.400
    es_q, ed_q, emr_unscaled_q = -100.010, -0.051, -0.420
    rec_tz = {"e_scf": es_t, "e_c_dyson": ed_t, "e_c_mr_os": emr_unscaled_t, "e_tot": es_t + ed_t + 0.65 * emr_unscaled_t}
    rec_qz = {"e_scf": es_q, "e_c_dyson": ed_q, "e_c_mr_os": emr_unscaled_q, "e_tot": es_q + ed_q + 0.65 * emr_unscaled_q}

    out = vh.extrapolate_cbs_tq(rec_tz, rec_qz)
    # Exact shift conservation: d_scf + d_dyson + d_corr_other == d_tot
    assert out["d_scf_q_minus_t"] + out["d_dyson_q_minus_t"] + out["d_corr_other_q_minus_t"] == pytest.approx(
        out["d_tot_q_minus_t"], abs=1e-14
    )
    assert out["d_corr_other_q_minus_t"] == pytest.approx(0.65 * (emr_unscaled_q - emr_unscaled_t), abs=1e-14)

    # Changing the unscaled e_c_mr_os field MUST NOT change CBS if e_tot & e_scf are unchanged!
    rec_tz_alt = dict(rec_tz, e_c_mr_os=-999.0)
    rec_qz_alt = dict(rec_qz, e_c_mr_os=-999.0)
    out_alt = vh.extrapolate_cbs_tq(rec_tz_alt, rec_qz_alt)
    assert out_alt["e_tot_cbs_nv2011"] == pytest.approx(out["e_tot_cbs_nv2011"], abs=1e-14)
    assert out_alt["e_tot_cbs_qzscf_helg3"] == pytest.approx(out["e_tot_cbs_qzscf_helg3"], abs=1e-14)

    # Verify exact Helgaker X^-3 correlation limit when correlation decays as A * X^-3
    ec_inf = -0.300
    a_coef = 0.27
    rt = {"e_scf": -50.0, "e_tot": -50.0 + ec_inf + a_coef / (3.0 ** 3)}
    rq = {"e_scf": -50.0, "e_tot": -50.0 + ec_inf + a_coef / (4.0 ** 3)}
    ex = vh.extrapolate_cbs_tq(rt, rq)
    assert ex["e_tot_cbs_qzscf_helg3"] == pytest.approx(-50.0 + ec_inf, abs=1e-12)


# ---------------------------------------------------------------------------
# 3. Multi-Shard Order-Independent Merger with Preset Aliasing
# ---------------------------------------------------------------------------
def test_merged_converged_cache_aliasing_and_variational_resolution(tmp_path: Path):
    """Order-independent merge must alias v7_1 -> v7_2, ignore unconverged, and keep lowest e_scf."""
    f1 = tmp_path / "m6_old.jsonl"
    f2 = tmp_path / "v8_new.jsonl"
    f1.write_text(
        "\n".join([
            json.dumps({"key": "v7_1|HOLDOUT_PX13|def2-tzvp|molA", "rec": {"converged": True, "e_scf": -10.0, "e_tot": -10.5}}),
            json.dumps({"key": "v7_1|HOLDOUT_PX13|def2-tzvp|molB", "rec": {"converged": False, "e_scf": -99.0, "e_tot": -99.5}}),
        ]) + "\n",
        encoding="utf-8",
    )
    f2.write_text(
        "\n".join([
            # Lower converged e_scf for molA under v7_2 -> must win regardless of file order
            json.dumps({"key": "v7_2|HOLDOUT_PX13|def2-tzvp|molA", "rec": {"converged": True, "e_scf": -10.1, "e_tot": -10.6}}),
            json.dumps({"key": "v7_2|HOLDOUT_PX13|def2-tzvp|molB", "rec": {"converged": True, "e_scf": -20.0, "e_tot": -20.5}}),
        ]) + "\n",
        encoding="utf-8",
    )
    aliases = {"v7_1": "v7_2"}
    c12 = vh.load_merged_converged_cache([f1, f2], preset_aliases=aliases)
    c21 = vh.load_merged_converged_cache([f2, f1], preset_aliases=aliases)
    assert c12 == c21
    assert c12["v7_2|HOLDOUT_PX13|def2-tzvp|molA"]["e_scf"] == pytest.approx(-10.1)
    assert c12["v7_2|HOLDOUT_PX13|def2-tzvp|molB"]["e_tot"] == pytest.approx(-20.5)


# ---------------------------------------------------------------------------
# 4. Subset-Clustered Paired Bootstrap on GMTKN55 WTMAD-2 (K=15)
# ---------------------------------------------------------------------------
def test_paired_wtmad2_bootstrap_math_and_scale_domination_guard():
    """Verify exact WTMAD-2 formula, determinism, and immunity to single-large-subset domination."""
    # Exact arithmetic check on 2 subsets:
    # S1: 2 rxns, w=10, ctrl |err|=1.0 -> w*MAD=10; cand |err|=0.5 -> w*MAD=5
    # S2: 6 rxns, w=2,  ctrl |err|=4.0 -> w*MAD=8;  cand |err|=3.0 -> w*MAD=6
    # Goerigk WTMAD-2 = (2*10 + 6*8)/8 = 68/8 = 8.5 vs cand (2*5 + 6*6)/8 = 46/8 = 5.75 (delta = -2.75)
    # Equal-subset WTMAD-2 = (10 + 8)/2 = 9.0 vs cand (5 + 6)/2 = 5.5 (delta = -3.50)
    rows = {
        "S1": [{"id": f"s1_{i}", "err_control": 1.0, "err_candidate": 0.5} for i in range(2)],
        "S2": [{"id": f"s2_{i}", "err_control": -4.0, "err_candidate": -3.0} for i in range(6)],
    }
    weights = {"S1": 10.0, "S2": 2.0}
    g1 = vh.paired_wtmad2_bootstrap(rows, weights, equal_subset_weight=False, n_boot=1000, seed=42)
    g2 = vh.paired_wtmad2_bootstrap(rows, weights, equal_subset_weight=False, n_boot=1000, seed=42)
    assert g1 == g2
    assert g1["wtmad2_control"] == pytest.approx(8.5)
    assert g1["wtmad2_candidate"] == pytest.approx(5.75)
    assert g1["delta_wtmad2"] == pytest.approx(-2.75)
    assert g1["subsets_improved"] == 2
    assert g1["significant_improvement_ci95"] is True

    eq = vh.paired_wtmad2_bootstrap(rows, weights, equal_subset_weight=True, n_boot=1000, seed=42)
    assert eq["wtmad2_control"] == pytest.approx(9.0)
    assert eq["wtmad2_candidate"] == pytest.approx(5.5)
    assert eq["delta_wtmad2"] == pytest.approx(-3.5)

    # Anti-domination guard: 1 huge subset (116 rxns, huge raw error drops 15 -> 10, w=0.18)
    # while 14 other subsets (20 rxns each, w=5.0) ALL worsen (+0.45 kcal/mol).
    # Raw reaction-pooled MAE is still negative (-1.15 kcal/mol) and falsely cheers;
    # K=15 WTMAD-2 (both Goerigk and equal-subset) MUST detect the regression!
    dom_rows = {"W4-11-holdout": [{"id": f"w_{i}", "err_control": 15.0, "err_candidate": 10.0} for i in range(116)]}
    dom_w = {"W4-11-holdout": 0.18}
    all_rxn = list(dom_rows["W4-11-holdout"])
    for k in range(14):
        s = f"SUB_{k:02d}"
        dom_rows[s] = [{"id": f"{s}_{i}", "cluster": f"{s}_{i}", "err_control": 1.0, "err_candidate": 1.45} for i in range(20)]
        dom_w[s] = 5.0
        all_rxn.extend(dom_rows[s])
    for r in dom_rows["W4-11-holdout"]:
        r["cluster"] = r["id"]

    naive_rxn = hs.paired_cluster_bootstrap(all_rxn, n_boot=2000, seed=7)
    assert naive_rxn["significant_improvement_ci95"] is True  # proves naive pooling is fooled!

    wtmad_k15 = vh.paired_wtmad2_bootstrap(dom_rows, dom_w, equal_subset_weight=False, n_boot=2000, seed=7)
    assert wtmad_k15["delta_wtmad2"] > 0.0
    assert wtmad_k15["significant_improvement_ci95"] is False
    assert wtmad_k15["significant_regression_ci95"] is True
    assert wtmad_k15["subsets_improved"] == 1
    assert wtmad_k15["subsets_worsened"] == 14

    wtmad_eq = vh.paired_wtmad2_bootstrap(dom_rows, dom_w, equal_subset_weight=True, n_boot=2000, seed=7)
    assert wtmad_eq["significant_regression_ci95"] is True


# ---------------------------------------------------------------------------
# 5. Unified v8 Promotion Rule Evaluator
# ---------------------------------------------------------------------------
def test_evaluate_v8_promotion_passes_and_blocks_correctly():
    """Promotion requires dual-basis + blind-15 WTMAD-2 + 3d-TM + Heavy NMR non-regression with 0 exclusions."""
    db_ok = {"subsets": {s: {"v8": {"pass_dual_basis_gate": True}} for s in ("ALKBDE10", "W4-11", "SIE4x4")}}
    g15_ok = {"gate_summary": {"pass_blind_gmtkn55_gate": True, "n_excluded": 0, "regressed_families_ci95": []}}
    tm_ok = {"tm_holdout": {"n_excluded": 0, "mae_candidate": 6.80, "significant_regression_ci95": False}}
    nmr_ok = {
        "heavy_nuclei": {"n_excluded": 0, "mae_candidate": 6.40, "significant_regression_ci95": False},
        "proton_1H": {"n_excluded": 0, "mae_candidate": 0.19},
    }

    res = vh.evaluate_v8_promotion(
        dual_basis_report=db_ok, blind_gmtkn55_report=g15_ok, blind_tm_report=tm_ok, blind_nmr_report=nmr_ok
    )
    assert res["promote_v8_flagship"] is True
    assert res["checks"]["blind_nmr_heavy_stretch_6_50"] is True
    assert res["blockers"] == []

    # Any single failure (e.g. Heavy NMR 1H regression or dual-basis W4-11 fail) must block promotion
    db_bad = {"subsets": {
        "ALKBDE10": {"v8": {"pass_dual_basis_gate": True}},
        "W4-11": {"v8": {"pass_dual_basis_gate": False}},
        "SIE4x4": {"v8": {"pass_dual_basis_gate": True}},
    }}
    res_bad = vh.evaluate_v8_promotion(
        dual_basis_report=db_bad, blind_gmtkn55_report=g15_ok, blind_tm_report=tm_ok, blind_nmr_report=nmr_ok
    )
    assert res_bad["promote_v8_flagship"] is False
    assert any("W4-11" in b for b in res_bad["blockers"])
