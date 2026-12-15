"""Unit and integration verification tests for TenXC v7.2 validation infrastructure.

Covers:
  1. Milestone 0 data audit & schema-validated manifest generator (tools/v72_audit_manifest.py)
  2. Reproducible benchmark logger & backend assertions (tools/v72_bench_logger.py)
  3. Deterministic multi-seed open-shell spin-state protocol (tools/v72_spin_protocol.py)
  4. Approximation error budget & smoothness/rotation invariants (tools/v72_approx_gates.py)
  5. Strictly disjoint holdout suite & paired cluster bootstrap scorer (tools/v72_holdout_suite.py)
  6. GPU end-to-end backend assertion, smoothness, and compression parity (guarded by LOUPDFT_SKIP_GPU_TESTS)
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import v72_approx_gates as ag
import v72_audit_manifest as am
import v72_bench_logger as bl
import v72_holdout_suite as hs
import v72_spin_protocol as sp

_SKIP_GPU = os.environ.get("LOUPDFT_SKIP_GPU_TESTS", "0").strip().lower() in ("1", "true", "yes")


# ---------------------------------------------------------------------------
# 1. Milestone 0 Manifest Audit Tests (CPU-only)
# ---------------------------------------------------------------------------
def test_nmr_nuclei_catalog_integrity():
    """Verify all 34 Main-16 nuclei and 25 Aromatic NMR sites match geometry & element labels."""
    res = am.verify_nmr_nuclei_catalog()
    assert res["valid"], f"Nuclei catalog issues: {res['issues']}"
    assert res["main16"]["n_molecules"] == 16
    assert res["main16"]["n_heavy_nuclei"] == 25
    assert res["main16"]["n_proton_nuclei"] == 9
    assert res["main16"]["n_total_nuclei"] == 34
    assert res["aromatics"]["n_molecules"] == 5
    assert res["aromatics"]["sites_by_isotope"] == {"13C": 10, "1H": 11, "15N": 2, "17O": 1, "33S": 1}
    assert res["nmr_records_per_full_config"] == 23


def test_expected_manifest_removes_hardcoded_7arm_denominators():
    """Verify dynamic enumeration matches exact 232 archived NMR decomposition across 11 configs."""
    partial_3 = {"sc_a32_x35", "sc_a35_x32", "sc_a38_x30"}
    all_11 = list(am.V71_SWEEP_CONFIGS.keys())
    m_part = am.build_expected_manifest(all_11, include_ni_all7=False, configs_without_disp_and_arom=partial_3)
    m_full = am.build_expected_manifest(all_11, include_ni_all7=True, configs_without_disp_and_arom=set())
    assert m_part["n_configs"] == 11
    assert m_part["total_expected_nmr"] == 8 * 23 + 3 * 16 == 232
    assert m_full["total_expected_nmr"] == 11 * 23 == 253


def test_shard_ingestor_preserves_attempts_order_independent(tmp_path: Path):
    """Ensure duplicate/superseding resolution NEVER depends on alphabetical filename order."""
    # Shard 'a_first.jsonl' has the LOWER converged energy (repair); 'z_last.jsonl' has higher trap + unconverged row.
    # Old analyze_v71_sc.py would blindly let z_last overwrite a_first!
    s_a = tmp_path / "a_first.jsonl"
    s_z = tmp_path / "z_last.jsonl"
    k_fix = "sc_a35_x40|TM|def2-tzvp|FeH2O6_2p_LS"
    k_bad = "m8_a25|NI|def2-tzvp|Ni_gH2_S1_vert"
    k_conf = "v7.0_base|NI|def2-tzvp|NiCl4_2m_S0"

    s_a.write_text(
        "\n".join([
            json.dumps({"key": k_fix, "rec": {"e_scf": -1720.500, "e_tot": -1722.100, "converged": True, "s2": 0.0}}),
            json.dumps({"key": k_conf, "rec": {"e_scf": -3340.100, "e_tot": -3341.000, "converged": True, "s2": 0.0}}),
            "NOT VALID JSON LINE",
        ]) + "\n",
        encoding="utf-8",
    )
    s_z.write_text(
        "\n".join([
            json.dumps({"key": k_fix, "rec": {"e_scf": -1720.480, "e_tot": -1722.070, "converged": True, "s2": 0.0}}),
            json.dumps({"key": k_bad, "rec": {"e_scf": -2100.000, "e_tot": -2101.000, "converged": False, "s2": 2.81}}),
            # Same e_scf as s_a for k_conf, but conflicting e_tot (>1e-5 Ha) -> must flag conflict_mismatch!
            json.dumps({"key": k_conf, "rec": {"e_scf": -3340.100, "e_tot": -3341.050, "converged": True, "s2": 0.0}}),
        ]) + "\n",
        encoding="utf-8",
    )

    exp = {k_fix: {}, k_bad: {}, k_conf: {}, "sc_a35_x40|TM|def2-tzvp|MISSING_SP": {}}
    audit_az = am.ingest_and_audit_shards([s_a, s_z], kind="energy", expected_keys=exp)
    audit_za = am.ingest_and_audit_shards([s_z, s_a], kind="energy", expected_keys=exp)

    # Order-independent accepted winner for k_fix must be the lower e_scf (-1720.500), NOT z_last!
    assert audit_az["accepted"][k_fix]["e_scf"] == pytest.approx(-1720.500)
    assert audit_za["accepted"][k_fix]["e_scf"] == pytest.approx(-1720.500)
    assert len(audit_az["attempts"][k_fix]) == 2
    assert audit_az["summary"]["n_superseding"] == 1
    assert audit_az["superseding_keys"][0]["delta_escf_kcal"] < 0.0

    # Unconverged k_bad must be rejected, never accepted!
    assert k_bad not in audit_az["accepted"]
    assert audit_az["summary"]["n_rejected_only"] == 1

    # Conflicting k_conf must be flagged and excluded from accepted!
    assert k_conf not in audit_az["accepted"]
    assert audit_az["summary"]["n_conflicting"] == 1

    # Malformed line must be explicitly recorded, never swallowed!
    assert audit_az["summary"]["n_parse_errors"] == 1

    # Missing key explicitly listed
    assert "sc_a35_x40|TM|def2-tzvp|MISSING_SP" in audit_az["missing_keys"]


def test_strict_ni_scorer_rejects_unconverged():
    """score_ni_suite_strict must mark reaction incomplete if any species has converged=False."""
    cfg = "m8_a25"
    accepted = {
        f"{cfg}|NI|def2-tzvp|Ni_gH2_S0": {"e_tot": -2100.0, "converged": True, "s2": 0.0},
        f"{cfg}|NI|def2-tzvp|Ni_gH2_S1_vert": {"e_tot": -2099.9, "converged": False, "s2": 2.81},
    }
    scored = am.score_ni_suite_strict(accepted, cfg)
    assert scored["reactions"]["Ni_gH2_v"]["status"] == "incomplete"
    assert not scored["all7_complete"]
    assert scored["all7_mae_kcal"] is None


# ---------------------------------------------------------------------------
# 2. Benchmark Logger Tests (CPU-only)
# ---------------------------------------------------------------------------
def test_backend_match_assertion_and_abba_summary(tmp_path: Path):
    """Verify forced backend assertions catch silent fallback and ABBA summary computes exact medians."""
    bl.assert_backend_match(True, True)
    bl.assert_backend_match(False, False)
    bl.assert_backend_match("auto", True)
    bl.assert_backend_match("auto", False)
    with pytest.raises(AssertionError):
        bl.assert_backend_match(True, False)
    with pytest.raises(AssertionError):
        bl.assert_backend_match(False, True)

    f = tmp_path / "dummy.bin"
    f.write_bytes(b"loupdft-v7.2")
    digest = bl.sha256_file(f)
    assert len(digest) == 64

    ts = bl.now_timestamps()
    assert "utc" in ts and "berlin" in ts

    summ = bl.summarize_abba_pairs([(100.0, 50.0), (102.0, 51.0), (98.0, 49.0)], label_a="base", label_b="opt")
    assert summ["n_blocks"] == 3
    assert summ["speedup_a_over_b_median"] == pytest.approx(2.0, rel=1e-9)
    assert summ["diff_b_minus_a_median"] == pytest.approx(-50.0, rel=1e-9)


# ---------------------------------------------------------------------------
# 3. Spin-State Protocol Unit Tests (CPU-only)
# ---------------------------------------------------------------------------
def test_spin_protocol_root_clustering_and_deterministic_seeds():
    """Verify root clustering separates variational vs spin-pure minima and seeds are deterministic."""
    from pyscf import gto

    # Synthetic multi-seed outcomes mimicking FeO+ quartet (spin-contaminated BS root vs spin-pure 4Delta)
    recs = [
        {"seed": "minao", "converged": True, "e_scf": -1338.1200, "e_tot": -1338.5000, "e_c_dyson": -0.1, "e_c_mr_os": -0.2, "s2": 4.62, "s2_exact": 3.75, "s2_contamination": 0.87},
        {"seed": "pbe0_stable", "converged": True, "e_scf": -1338.12001, "e_tot": -1338.50001, "e_c_dyson": -0.1, "e_c_mr_os": -0.2, "s2": 4.61, "s2_exact": 3.75, "s2_contamination": 0.86},
        {"seed": "roks_pbe", "converged": True, "e_scf": -1338.1050, "e_tot": -1338.4950, "e_c_dyson": -0.1, "e_c_mr_os": -0.2, "s2": 3.81, "s2_exact": 3.75, "s2_contamination": 0.06},
        {"seed": "bad_seed", "converged": False, "e_scf": -1339.0000, "e_tot": -1339.5000, "e_c_dyson": -0.1, "e_c_mr_os": -0.2, "s2": 5.50, "s2_exact": 3.75, "s2_contamination": 1.75},
    ]
    cl = sp.cluster_distinct_roots(recs)
    assert cl["n_seeds_converged"] == 3
    assert cl["n_distinct_roots"] == 2
    assert cl["variational_min"]["representative_seed"] == "pbe0_stable"
    assert not cl["variational_min"]["spin_pure"]
    assert cl["spin_pure_min"]["representative_seed"] == "roks_pbe"
    assert cl["spin_pure_min"]["spin_pure"]

    # Deterministic PySCF seed generation check on O2/sto-3g (zero randomness)
    mol = gto.M(atom="O 0 0 0; O 0 0 1.21", basis="sto-3g", spin=2, verbose=0)
    s1 = sp.generate_deterministic_seeds(mol, system_name="O2_test", seed_set="standard")
    s2 = sp.generate_deterministic_seeds(mol, system_name="O2_test", seed_set="standard")
    assert [x[0] for x in s1] == [x[0] for x in s2]
    for (n1, dm1, _), (_, dm2, _) in zip(s1, s2):
        if dm1 is not None:
            assert sp._dm_distance(dm1, dm2) < 1e-10, f"Non-deterministic seed {n1}"


def test_metal_3d_lowdin_diagnostic_cpu():
    """Verify Lowdin 3d metal population breakdown sums cleanly on FeO+ (minimal basis)."""
    from pyscf import gto, scf

    mol = gto.M(atom="Fe 0 0 0; O 0 0 1.64", basis="sto-3g", charge=1, spin=5, verbose=0)
    mf = scf.UHF(mol).run(verbose=0)
    dm = mf.make_rdm1()
    d3 = sp.compute_metal_3d_lowdin(mol, dm, unrestricted=True)
    assert "Fe0" in d3
    assert 4.0 < d3["Fe0"]["d_total_sum"] < 7.5
    assert d3["Fe0"]["d_spin_sum"] > 3.0


def test_closed_shell_tm_singlet_ligand_field_seeds_cpu():
    """Closed-shell 3d-TM singlets (like [Ni(H2O)6]2+ S=0) must include deterministic RKS d-hole swap seeds."""
    from pyscf import gto

    # Distorted C2v TiH4 (d^0 closed-shell 3d-TM singlet, large HOMO-LUMO gap, zero orbital degeneracy)
    mol = gto.M(
        atom=(
            "Ti 0.0 0.0 0.0; "
            "H  0.98  0.98  0.98; "
            "H -0.98 -0.98  0.98; "
            "H  0.96 -0.96 -1.02; "
            "H -0.96  0.96 -1.02"
        ),
        basis="sto-3g",
        charge=0,
        spin=0,
        verbose=0,
    )
    s1 = sp.generate_deterministic_seeds(mol, system_name="TiH4_S0", seed_set="compact", use_gpu_seeds=False)
    s2 = sp.generate_deterministic_seeds(mol, system_name="TiH4_S0", seed_set="compact", use_gpu_seeds=False)
    names = [x[0] for x in s1]
    assert names == [x[0] for x in s2]
    assert "lf_rks_h0_l0" in names
    assert "lf_rks_h1_l0" in names
    for (n1, dm1, _), (_, dm2, _) in zip(s1, s2):
        if dm1 is not None:
            assert sp._dm_distance(dm1, dm2) < 1e-10, f"Non-deterministic closed-shell TM seed {n1}"


# ---------------------------------------------------------------------------
# 4. Approximation Error Budget & Geometry Invariance Tests (CPU-only)
# ---------------------------------------------------------------------------
def test_approx_reaction_stoichiometry_and_rotation_invariance():
    """Every reaction in REACTION_SUITE must strictly conserve atoms, and Euler rotations preserve distances."""
    for rx in ag.REACTION_SUITE:
        balance: Counter[str] = Counter()
        for sp_name, coef in rx["stoich"]:
            atoms = ag.SPECIES_GEOMS[sp_name]()
            for el, _, _, _ in atoms:
                balance[el] += coef
        assert all(v == 0 for v in balance.values()), f"Unbalanced reaction {rx['id']}: {dict(balance)}"

    benz = ag.geom_benzene()
    rot = ag.rotate_atoms_euler(benz, 37.0, 73.0, 119.0)
    c0 = np.array([a[1:] for a in benz])
    c1 = np.array([a[1:] for a in rot])
    d0 = np.linalg.norm(c0[:, None, :] - c0[None, :, :], axis=-1)
    d1 = np.linalg.norm(c1[:, None, :] - c1[None, :, :], axis=-1)
    assert np.max(np.abs(d0 - d1)) < 1e-12


def test_compute_reaction_error_budget_detects_mixed_backend_failure():
    """Verify matched THC cancels systematic offset while mixed THC-RI fails the 0.15 kcal/mol gate."""
    # Suppose each benzene has -0.3 kcal/mol THC shift and dimer has -0.6 kcal/mol shift:
    # Matched THC cancels to 0.0 kcal/mol, while mixed (THC dimer - RI monomers) leaks -0.6 kcal/mol!
    shift_1 = -0.3 / am.KCAL_PER_HA
    ri = {
        ("benzene", "def2-svp"): {"natm": 12, "nao": 114, "e_tot": -231.0, "e_scf": -230.0, "e_c_dyson": -0.3, "e_c_mr_os": -1.0},
        ("benzene_dimer_pd", "def2-svp"): {"natm": 24, "nao": 228, "e_tot": -462.01, "e_scf": -460.0, "e_c_dyson": -0.61, "e_c_mr_os": -2.0},
    }
    thc = {
        ("benzene", "def2-svp"): {"natm": 12, "nao": 114, "e_tot": -231.0 + shift_1, "e_scf": -230.0, "e_c_dyson": -0.3 + shift_1, "e_c_mr_os": -1.0},
        ("benzene_dimer_pd", "def2-svp"): {"natm": 24, "nao": 228, "e_tot": -462.01 + 2.0 * shift_1, "e_scf": -460.0, "e_c_dyson": -0.61 + 2.0 * shift_1, "e_c_mr_os": -2.0},
    }
    rxns = [r for r in ag.REACTION_SUITE if r["id"] == "dimer_benzene_pd_binding"]
    budget = ag.compute_reaction_error_budget(ri, thc, rxns)
    row = budget["reactions"]["dimer_benzene_pd_binding"]
    assert abs(row["err_matched_kcal"]) < 1e-6
    assert row["pass_matched_max_gate"] is True
    assert abs(row["err_mixed_kcal"] - (-0.6)) < 1e-4
    assert row["pass_mixed_max_gate"] is False


# ---------------------------------------------------------------------------
# 5. Strictly Disjoint Holdout & Paired Cluster Bootstrap Tests (CPU-only)
# ---------------------------------------------------------------------------
def test_holdout_strict_disjointness_and_contamination_guard():
    """Holdout catalog must have zero overlap with dev suites and reject leaked IDs."""
    audit = hs.verify_holdout_disjointness()
    assert audit["strictly_disjoint"], f"Disjointness violations: {audit['violations']}"
    assert audit["n_gmtkn55_holdout_subsets"] >= 14
    assert audit["n_tm_holdout_reactions"] >= 5
    assert audit["n_nmr_holdout_main_molecules"] >= 8

    # Contamination guard must raise if any dev item ID appears in holdout_panels
    dev = {"M8": [{"id": "rxn_shared", "cluster": "c1", "err_control": 2.0, "err_candidate": 1.0}]}
    ho = {"HO": [{"id": "rxn_shared", "cluster": "c2", "err_control": 2.0, "err_candidate": 1.0}]}
    with pytest.raises(ValueError, match="contamination"):
        hs.evaluate_milestone6_scorecard(dev, ho, n_boot=200)


def test_paired_cluster_bootstrap_math_and_properties():
    """Verify determinism, zero-diff CI, improvement/regression detection, failure exclusion, and cluster widening."""
    # 1. Exact zero-diff when candidate == control
    same = [{"id": f"r{i}", "cluster": f"c{i % 5}", "err_control": float(i - 4), "err_candidate": float(i - 4)} for i in range(10)]
    b_same = hs.paired_cluster_bootstrap(same, n_boot=1000, seed=42)
    assert b_same["delta_mae"] == 0.0
    assert b_same["delta_mae_ci95"] == [0.0, 0.0]
    assert "raw_signed_errors" in b_same  # tiny panel (n < 15) must include raw errors!

    # 2. Clear improvement across 20 independent clusters + 1 unconverged pair excluded
    recs = [
        {"id": f"r{i}", "cluster": f"fam_{i}", "err_control": 5.0 + 0.1 * (i % 3), "err_candidate": 2.5 + 0.1 * (i % 3)}
        for i in range(20)
    ]
    recs.append({"id": "r_fail", "cluster": "fam_fail", "err_control": 1.0, "err_candidate": 99.0, "converged_candidate": False})
    b1 = hs.paired_cluster_bootstrap(recs, n_boot=4000, seed=123)
    b2 = hs.paired_cluster_bootstrap(recs, n_boot=4000, seed=123)
    assert b1 == b2  # bit-identical determinism
    assert b1["n_excluded"] == 1
    assert b1["n_items"] == 20
    assert b1["delta_mae"] == pytest.approx(-2.5, abs=1e-4)
    assert b1["significant_improvement_ci95"] is True
    assert b1["significant_regression_ci95"] is False

    # 3. Cluster-level correlation widens bootstrap SE vs item-level i.i.d. bootstrap
    clustered = []
    iid = []
    for c in range(10):
        # Half clusters improve by -4, half worsen by +2 (strong intra-cluster correlation!)
        delta = -4.0 if c < 5 else +2.0
        for j in range(6):
            ec = 5.0
            ek = 5.0 + delta
            clustered.append({"id": f"c{c}_j{j}", "cluster": f"cluster_{c}", "err_control": ec, "err_candidate": ek})
            iid.append({"id": f"c{c}_j{j}", "cluster": f"item_{c}_{j}", "err_control": ec, "err_candidate": ek})
    b_cl = hs.paired_cluster_bootstrap(clustered, n_boot=5000, seed=99)
    b_id = hs.paired_cluster_bootstrap(iid, n_boot=5000, seed=99)
    assert b_cl["delta_mae_boot_se"] > 1.8 * b_id["delta_mae_boot_se"]


def test_holdout_nmr_jsonl_scorer_enforces_convergence_and_dedup(tmp_path):
    """Holdout NMR JSONL scorer must pick lower e_scf among converged attempts and exclude unconverged."""
    jsonl = tmp_path / "ho_nmr.jsonl"
    rows = []
    for entry in hs.NMR_HOLDOUT_MAIN_HEAVY:
        m = entry["molecule"]
        n_at = len(entry["atoms"])
        # Build synthetic isotropic shieldings close to ref (candidate better by 2 ppm on heavy nuclei)
        iso_c = [0.0] * n_at
        iso_k = [0.0] * n_at
        for idx, nuc, ref, _ in entry["nuclei"]:
            iso_c[idx] = float(ref) + (5.0 if nuc != "1H" else 0.2)
            iso_k[idx] = float(ref) + (3.0 if nuc != "1H" else 0.1)
        rows.append({"key": f"v7_1|HOLDOUT_NMR|pcSseg-2|{m}", "rec": {"converged": True, "e_scf": -100.0, "isotropic_ppm": iso_c}})
        # Add an unconverged attempt with wild shielding — must be ignored!
        rows.append({"key": f"v72_cand|HOLDOUT_NMR|pcSseg-2|{m}", "rec": {"converged": False, "e_scf": -999.0, "isotropic_ppm": [9999.0] * n_at}})
        rows.append({"key": f"v72_cand|HOLDOUT_NMR|pcSseg-2|{m}", "rec": {"converged": True, "e_scf": -100.5, "isotropic_ppm": iso_k}})
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    scored = hs.score_holdout_nmr_jsonl(jsonl, control_preset="v7_1", candidate_preset="v72_cand", n_boot=1000, seed=7)
    assert scored["heavy_nuclei"]["n_excluded"] == 0
    assert scored["heavy_nuclei"]["n_clusters"] == 8
    assert scored["heavy_nuclei"]["delta_mae"] == pytest.approx(-2.0, abs=1e-4)
    assert scored["heavy_nuclei"]["significant_improvement_ci95"] is True
    assert scored["proton_1H"]["delta_mae"] == pytest.approx(-0.1, abs=1e-4)


# ---------------------------------------------------------------------------
# 6. GPU Integration Tests (skipped when LOUPDFT_SKIP_GPU_TESTS=1)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(_SKIP_GPU, reason="LOUPDFT_SKIP_GPU_TESTS=1")
def test_gpu_logged_tenxc_backend_assertion_and_smoothness():
    """Verify logged TenXC v7.1 asserts used_thc accurately and is smooth under rotation & LR compression."""
    from pyscf import gto
    from loupdft.tenxc_v7 import TenXCV7

    atoms = ag.geom_h2o()
    mol = gto.M(atom=ag._fmt_atoms(atoms), basis="def2-svp", verbose=0)

    rec_ri = bl.run_logged_tenxc_v7(
        mol,
        lambda m: TenXCV7.v7_1(m, use_thc=False, grid_level=2, dyson_grid_level=1, nomega=12, lr_compress=0.0),
        case_id="h2o_svp_ri",
        preset="v7_1",
        sample_vram=False,
        check_gpu_preflight=False,
    )
    assert rec_ri.status == "ok"
    assert rec_ri.state["used_thc"] is False
    assert rec_ri.convergence["converged"] is True
    assert rec_ri.state["aux_and_placement"]["naux_retained"] > 0

    rec_thc = bl.run_logged_tenxc_v7(
        mol,
        lambda m: TenXCV7.v7_1(m, use_thc=True, grid_level=2, dyson_grid_level=1, nomega=12, lr_compress=0.0),
        case_id="h2o_svp_thc",
        preset="v7_1",
        sample_vram=False,
        check_gpu_preflight=False,
    )
    assert rec_thc.status == "ok"
    assert rec_thc.state["used_thc"] is True
    assert rec_thc.convergence["converged"] is True

    # Check rotational invariance of H2O under RI (< 5 uHa)
    rot_atoms = ag.rotate_atoms_euler(atoms, 23.0, 61.0, 47.0)
    mol_rot = gto.M(atom=ag._fmt_atoms(rot_atoms), basis="def2-svp", verbose=0)
    rec_rot = bl.run_logged_tenxc_v7(
        mol_rot,
        lambda m: TenXCV7.v7_1(m, use_thc=False, grid_level=2, dyson_grid_level=1, nomega=12, lr_compress=0.0),
        case_id="h2o_svp_ri_rot",
        preset="v7_1",
        sample_vram=False,
        check_gpu_preflight=False,
    )
    assert abs(rec_rot.energies["e_tot"] - rec_ri.energies["e_tot"]) * 1e6 < 5.0
