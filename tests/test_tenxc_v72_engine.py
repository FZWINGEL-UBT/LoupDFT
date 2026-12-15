"""Unit and parity tests for TenXC v7.2-engine (Milestone 2 resource & performance engineering on frozen v7.1 physics)."""

from __future__ import annotations

import os
import contextlib
import numpy as np
import pytest
from pyscf import gto

from loupdft.gto import DensityFit, ThcFit
from loupdft.tenxc_v7 import TenXCV7


@contextlib.contextmanager
def _env(**overrides):
    saved = {k: os.environ.get(k) for k in overrides}
    try:
        for k, v in overrides.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _mol_h2o(basis="def2-svp"):
    return gto.M(
        atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587",
        basis=basis,
        verbose=0,
    )


def _mol_ethanol(basis="def2-svp"):
    return gto.M(
        atom=(
            "C -0.422 0.246 0.000; C 1.077 0.068 0.000; O -1.031 -1.028 0.000; "
            "H -0.742 0.799 0.890; H -0.742 0.799 -0.890; H 1.547 1.056 0.000; "
            "H 1.404 -0.471 0.893; H 1.404 -0.471 -0.893; H -1.986 -0.899 0.000"
        ),
        basis=basis,
        verbose=0,
    )


def _mol_o2_triplet(basis="def2-svp"):
    return gto.M(atom="O 0 0 0; O 0 0 1.2075", basis=basis, spin=2, verbose=0)


def _mol_oh_radical(basis="def2-svp"):
    return gto.M(atom="O 0 0 0; H 0 0 0.97", basis=basis, spin=1, verbose=0)


def _mol_alkane(nc: int, basis="def2-svp"):
    cc, ch = 1.535, 1.094
    ang = np.radians(109.4712206)
    dx = cc * np.sin(0.5 * ang)
    dz = cc * np.cos(0.5 * ang)
    atoms = []
    for i in range(nc):
        x = i * dx
        z = (0.5 * dz) if (i % 2 == 0) else (-0.5 * dz)
        atoms.append(("C", (x, 0.0, z)))
        sgn = 1.0 if (i % 2 == 0) else -1.0
        atoms.append(("H", (x, ch * np.sin(0.5 * ang), z + sgn * ch * np.cos(0.5 * ang))))
        atoms.append(("H", (x, -ch * np.sin(0.5 * ang), z + sgn * ch * np.cos(0.5 * ang))))
    atoms.append(("H", (-ch * np.sin(0.5 * ang), 0.0, 0.5 * dz - ch * np.cos(0.5 * ang))))
    sgn_e = 1.0 if ((nc - 1) % 2 == 0) else -1.0
    atoms.append(("H", ((nc - 1) * dx + ch * np.sin(0.5 * ang), 0.0, 0.5 * dz * sgn_e - sgn_e * ch * np.cos(0.5 * ang))))
    return gto.M(atom=atoms, basis=basis, verbose=0)


def test_theta_only_thc_parity_and_syevd_fallback():
    """Theta-only THC matches full THC to machine precision (FP64) and handles Cholesky+TRSM and syevd fallback."""
    mol = _mol_ethanol("def2-svp")
    tx = TenXCV7.v7_1(mol, use_thc=True, ozaki_slices=0, single_switch=None)
    try:
        tx.build()
        tx.run_scf_only()
        c = tx.mo_coeff
        eps = tx.mo_energy
        nocc = mol.nelectron // 2
        ncore = 3
        co_full, cv = c[:, :nocc], c[:, nocc:]
        eo_act, ev = eps[ncore:nocc], eps[nocc:]
        from loupdft.tenxc import imaginary_freq_quadrature
        from loupdft.tenxc_v7 import _thc_v7_corr_rks

        dmin = max(1e-4, float(ev.min() - eo_act.max()))
        dmax = max(dmin + 1.0, float(ev.max() - eo_act.min()))
        om, wt = imaginary_freq_quadrature(tx.nomega, dmin, dmax)

        with ThcFit(tx.fit_j, theta_only=False) as thc_full:
            c_full = _thc_v7_corr_rks(
                tx.fit_j, thc_full, co_full, ncore, cv, eo_act, ev, tx._dyson_pts,
                tx.omega_lo, tx._corr_omega_hi, tx._corr_sigma2, om, wt,
                ozaki_slices=0, fxc_mode=tx.fxc_mode, pgg_rho_cut=tx.pgg_rho_cut,
            )
            info_full = thc_full.info_ex()

        with ThcFit(tx.fit_j, theta_only=True) as thc_to:
            c_to = _thc_v7_corr_rks(
                tx.fit_j, thc_to, co_full, ncore, cv, eo_act, ev, tx._dyson_pts,
                tx.omega_lo, tx._corr_omega_hi, tx._corr_sigma2, om, wt,
                ozaki_slices=0, fxc_mode=tx.fxc_mode, pgg_rho_cut=tx.pgg_rho_cut,
            )
            c_to_f32 = _thc_v7_corr_rks(
                tx.fit_j, thc_to, co_full, ncore, cv, eo_act, ev, tx._dyson_pts,
                tx.omega_lo, tx._corr_omega_hi, tx._corr_sigma2, om, wt,
                ozaki_slices=-1, fxc_mode=tx.fxc_mode, pgg_rho_cut=tx.pgg_rho_cut,
            )
            info_to = thc_to.info_ex()

        with _env(LOUPDFT_THC_FORCE_SYEVD="1"), ThcFit(tx.fit_j, theta_only=True) as thc_ev:
            c_ev = _thc_v7_corr_rks(
                tx.fit_j, thc_ev, co_full, ncore, cv, eo_act, ev, tx._dyson_pts,
                tx.omega_lo, tx._corr_omega_hi, tx._corr_sigma2, om, wt,
                ozaki_slices=0, fxc_mode=tx.fxc_mode, pgg_rho_cut=tx.pgg_rho_cut,
            )
            info_ev = thc_ev.info_ex()

        assert info_full["theta_only"] is False
        assert info_to["theta_only"] is True
        assert info_to["solver_mode"] == 1
        assert info_to["solve_residual"] <= 1.0e-6
        assert info_ev["theta_only"] is True
        assert info_ev["solver_mode"] == 3

        for key in ("ec_drpa", "ec_dyson", "ec_mr_os", "ec_os_hi", "ec_os_lo"):
            assert abs(c_to[key] - c_full[key]) < 1.0e-7, f"theta_only FP64 mismatch on {key}"
            assert abs(c_ev[key] - c_full[key]) < 1.0e-7, f"syevd fallback FP64 mismatch on {key}"
            assert abs(c_to[key] - c_ev[key]) < 1.0e-7, f"cholesky vs syevd FP64 mismatch on {key}"
            assert abs(c_to_f32[key] - c_full[key]) < 5.0e-6, f"theta_only FP32 mismatch on {key}"
    finally:
        tx.close()


def test_tiled_ri_parity_rks_uks_diff_and_ring():
    """Tiled/panelled RI matches in-core RI identically for RKS/UKS, diff/ring, and FP64/FP32."""
    cases = [
        ("rks_diff_f64", _mol_ethanol("def2-svp"), TenXCV7.v7_1, 0, 1e-10),
        ("rks_diff_f32", _mol_ethanol("def2-svp"), TenXCV7.v7_1, -1, 5e-6),
        ("rks_ring_f64", _mol_h2o("def2-svp"), TenXCV7.v7_1_tm, 0, 1e-10),
        ("rks_ring_f32", _mol_h2o("def2-svp"), TenXCV7.v7_1_tm, -1, 5e-6),
        ("uks_diff_f64", _mol_oh_radical("def2-svp"), TenXCV7.v7_1, 0, 1e-10),
        ("uks_diff_f32", _mol_oh_radical("def2-svp"), TenXCV7.v7_1, -1, 5e-6),
    ]
    for name, mol, factory, oz, tol in cases:
        with _env(LOUPDFT_V7_RI_TILED="0"):
            with factory(mol, use_thc=False, ozaki_slices=oz, single_switch=None) as tx0:
                r0 = tx0.kernel()
                p0 = tx0.last_profile
        with _env(LOUPDFT_V7_RI_TILED="1"):
            with factory(mol, use_thc=False, ozaki_slices=oz, single_switch=None) as tx1:
                r1 = tx1.kernel()
                p1 = tx1.last_profile
        assert r0.converged and r1.converged
        assert p0["corr"]["counts"]["tiled_ri"] is False
        assert p1["corr"]["counts"]["tiled_ri"] is True
        assert p1["corr"]["counts"]["ri_panels"] >= 1
        assert p1["corr"]["counts"]["ri_passes"] >= 1
        assert abs(r1.e_tot - r0.e_tot) < tol, f"{name}: e_tot diff={abs(r1.e_tot - r0.e_tot):.3e}"
        assert abs(r1.e_c_dyson - r0.e_c_dyson) < tol, f"{name}: dyson diff={abs(r1.e_c_dyson - r0.e_c_dyson):.3e}"
        assert abs(r1.e_c_mr_os - r0.e_c_mr_os) < tol, f"{name}: mros diff={abs(r1.e_c_mr_os - r0.e_c_mr_os):.3e}"
        assert abs(r1.e_drpa_lr - r0.e_drpa_lr) < tol, f"{name}: drpa diff={abs(r1.e_drpa_lr - r0.e_drpa_lr):.3e}"


def test_screened_host_spill_df_and_compressed_pipeline():
    """Screened row_index_ works in split/host-spilled GtoDf, compressed flush_raw pipeline, defer_j/take_j, and TenXCV7."""
    mol = _mol_alkane(8, "def2-svp")
    with _env(LOUPDFT_GTO_HOST_B="0"):
        with TenXCV7.v7_1(mol, use_thc=False, ozaki_slices=-1) as tx_res:
            r_res = tx_res.kernel()
            dm_ref = tx_res.make_rdm1()
            co_ref = tx_res.mo_coeff[:, : mol.nelectron // 2]
            j_ref = tx_res.fit_j.get_j(dm_ref)
            kj_ref = tx_res.fit_j.get_k_factors(co_ref)
            tx_res._ensure_fit_x(for_response=False)
            kx_ref = tx_res.fit_x.get_k_factors(co_ref)

    # Force split host spill on BOTH uncompressed fit_j and compressed fit_x (exercises screened row_index_ + pipeline!).
    with _env(LOUPDFT_GTO_B_DEVICE_GIB="0.002", LOUPDFT_GTO_UNPACK_MB="32"):
        with TenXCV7.v7_1(mol, use_thc=False, ozaki_slices=-1) as tx_sp:
            tx_sp.build()
            assert tx_sp.fit_j.b_device_cols < tx_sp.fit_j.naux, "fit_j should be split to host"
            assert tx_sp.fit_x.b_device_cols < tx_sp.fit_x.naux, "fit_x should be split to host"
            # Verify defer_j + get_k_factors + take_j on screened split fit_j.
            tx_sp.fit_j.defer_j(dm_ref)
            kj_sp = tx_sp.fit_j.get_k_factors(co_ref)
            j_sp = tx_sp.fit_j.take_j()
            kx_sp = tx_sp.fit_x.get_k_factors(co_ref)
            assert np.max(np.abs(j_sp - j_ref)) < 1.0e-10
            assert np.max(np.abs(kj_sp - kj_ref)) < 1.0e-10
            assert np.max(np.abs(kx_sp - kx_ref)) < 1.0e-10
            r_sp = tx_sp.kernel()
            assert r_sp.converged
            assert abs(r_sp.e_scf - r_res.e_scf) < 1.0e-9
            assert abs(r_sp.e_tot - r_res.e_tot) < 5.0e-6


def test_thc_multibatch_single_pass_parity():
    """Multi-batch THC single-pass Pi0 host accumulation matches single-batch THC for RKS & UKS."""
    for mol, tol_f64, tol_f32 in [(_mol_ethanol("def2-svp"), 1e-10, 5e-6), (_mol_oh_radical("def2-svp"), 1e-10, 5e-6)]:
        for oz, tol in [(0, tol_f64), (-1, tol_f32)]:
            with _env(LOUPDFT_THC_FORCE_BATCH_MAX=None):
                with TenXCV7.v7_1(mol, use_thc=True, ozaki_slices=oz, single_switch=None) as tx1:
                    r1 = tx1.kernel()
                    assert tx1.used_thc is True
            with _env(LOUPDFT_THC_FORCE_BATCH_MAX="4"):
                with TenXCV7.v7_1(mol, use_thc=True, ozaki_slices=oz, single_switch=None) as txm:
                    rm = txm.kernel()
                    pm = txm.last_profile
                    assert txm.used_thc is True
                    assert pm["corr"]["counts"]["nbatches"] >= 4
                    assert pm["corr"]["counts"]["bmax"] <= 4
            assert abs(rm.e_c_dyson - r1.e_c_dyson) < tol
            assert abs(rm.e_drpa_lr - r1.e_drpa_lr) < tol
            assert abs(rm.e_tot - r1.e_tot) < tol


def test_midpoint_incremental_k_and_exact_scf_parity():
    """1-pass midpoint incremental K + column pruning + periodic refresh converges to exact FP64 SCF energy."""
    for mol in (_mol_ethanol("def2-svp"), _mol_o2_triplet("def2-svp")):
        with TenXCV7.v7_1(mol, use_thc=False, single_switch=None, coarse_grid_level=None) as tx_ref:
            e_ref = tx_ref.run_scf_only()
            assert tx_ref.converged

        # single_switch=5e-3 explicitly engages the incremental K / Vref regime before exact FP64 polish.
        for sw in (1.0e-4, 5.0e-3):
            with TenXCV7.v7_1(mol, use_thc=False, single_switch=sw) as tx:
                e_acc = tx.run_scf_only()
                assert tx.converged
                assert tx.last_scf_grad_max < tx.conv_tol_grad
                assert abs(e_acc - e_ref) < 1.0e-9, f"SCF mismatch sw={sw}: {abs(e_acc - e_ref):.3e}"


def test_unified_planner_single_metric_and_response_hooks(monkeypatch):
    """Unified planner computes range-metric int2c2e once, retains _dyson_grids, and honors for_response."""
    mol = _mol_ethanol("def2-svp")
    calls = {"int2c2e_range": 0}
    orig_intor = gto.Mole.intor

    def counting_intor(self_mol, intor, *args, **kwargs):
        if intor == "int2c2e" and getattr(self_mol, "omega", 0.0) != 0.0:
            calls["int2c2e_range"] += 1
        return orig_intor(self_mol, intor, *args, **kwargs)

    monkeypatch.setattr(gto.Mole, "intor", counting_intor)

    # Energy-only: single int2c2e, fit_x released after kernel(), rehydrated with ZERO extra int2c2e.
    with TenXCV7.v7_1(mol, use_thc=False, for_response=False) as tx:
        res = tx.kernel()
        assert res.converged
        assert tx._dyson_grids is not None
        assert tx._dyson_grids.weights.size == tx._dyson_pts.shape[0]
        assert tx.fit_x is None
        assert calls["int2c2e_range"] == 1, f"Expected 1 range int2c2e call, got {calls['int2c2e_range']}"
        tx._ensure_fit_x(for_response=True)
        assert tx.fit_x is not None
        assert tx._fit_x_response_ready is True
        assert tx._fit_j_response_ready is True
        assert calls["int2c2e_range"] == 1, "Rehydrating fit_x should reuse cached _wfit_x_cache without int2c2e"

    # for_response=True: fit_x retained after kernel(), single int2c2e.
    calls["int2c2e_range"] = 0
    with TenXCV7.v7_1(mol, use_thc=False, for_response=True) as tx_r:
        res_r = tx_r.kernel()
        assert res_r.converged
        assert tx_r.fit_x is not None
        assert tx_r._fit_x_response_ready is True
        assert tx_r._fit_j_response_ready is True
        assert calls["int2c2e_range"] == 1


def test_reaction_budget_and_smoothness():
    """Verify <=3 uHa/atom & <=0.05 kcal/mol reaction accuracy for FP32 RI / tiled RI, and PES smoothness."""
    HA_TO_KCAL = 627.5094740631
    mols = {
        "ch4": gto.M(
            atom="C 0 0 0; H 0.629 0.629 0.629; H -0.629 -0.629 0.629; H -0.629 0.629 -0.629; H 0.629 -0.629 -0.629",
            basis="def2-svp", verbose=0,
        ),
        "c2h6": gto.M(
            atom=(
                "C 0 0 -0.766; C 0 0 0.766; H 1.020 0 -1.160; H -0.510 0.883 -1.160; "
                "H -0.510 -0.883 -1.160; H -1.020 0 1.160; H 0.510 -0.883 1.160; H 0.510 0.883 1.160"
            ),
            basis="def2-svp", verbose=0,
        ),
        "h2": gto.M(atom="H 0 0 0; H 0 0 0.7414", basis="def2-svp", verbose=0),
    }
    energies: dict[str, dict[str, float]] = {}
    for label, env_map, kw in [
        ("ri_f64", {"LOUPDFT_V7_RI_TILED": "0"}, dict(use_thc=False, ozaki_slices=0, single_switch=None)),
        ("ri_f32", {"LOUPDFT_V7_RI_TILED": "0"}, dict(use_thc=False, ozaki_slices=-1)),
        ("tiled_f32", {"LOUPDFT_V7_RI_TILED": "1"}, dict(use_thc=False, ozaki_slices=-1)),
    ]:
        energies[label] = {}
        with _env(**env_map):
            for mname, mol in mols.items():
                with TenXCV7.v7_1(mol, **kw) as tx:
                    energies[label][mname] = tx.kernel().e_tot

    rxn_ref = (2.0 * energies["ri_f64"]["ch4"] - energies["ri_f64"]["c2h6"] - energies["ri_f64"]["h2"]) * HA_TO_KCAL
    for label in ("ri_f32", "tiled_f32"):
        for mname, mol in mols.items():
            uha_per_atom = abs(energies[label][mname] - energies["ri_f64"][mname]) * 1e6 / mol.natm
            assert uha_per_atom <= 3.0, f"{label} {mname}: {uha_per_atom:.3f} uHa/atom > 3.0"
        rxn = (2.0 * energies[label]["ch4"] - energies[label]["c2h6"] - energies[label]["h2"]) * HA_TO_KCAL
        assert abs(rxn - rxn_ref) <= 0.05, f"{label} reaction err={abs(rxn - rxn_ref):.4f} kcal/mol > 0.05"

    # Smoothness across small bond stretch for Theta-only THC and tiled RI (finite-difference curvature bounded).
    for mode, env_map in [(False, {"LOUPDFT_V7_RI_TILED": "1"}), (True, {})]:
        es = []
        with _env(**env_map):
            for r in (0.95, 0.97, 0.99):
                m = gto.M(atom=f"O 0 0 0; H 0 0 {r}; H 0 {r*0.97} {-r*0.24}", basis="def2-svp", verbose=0)
                with TenXCV7.v7_1(m, use_thc=mode, ozaki_slices=-1) as tx:
                    es.append(tx.kernel().e_tot)
        # Second difference must be smooth and positive near equilibrium.
        d2 = es[2] - 2.0 * es[1] + es[0]
        assert np.isfinite(d2) and d2 > 0.0 and d2 < 0.05


def test_telemetry_completeness():
    """All three correlation backends populate complete phase timers with <2% unattributed kernel wall time."""
    mol = _mol_ethanol("def2-svp")
    for backend, use_thc, env_map in [
        ("ri", False, {"LOUPDFT_V7_RI_TILED": "0"}),
        ("ri_tiled", False, {"LOUPDFT_V7_RI_TILED": "1"}),
        ("thc", True, {}),
    ]:
        with _env(**env_map):
            with TenXCV7.v7_1(mol, use_thc=use_thc, ozaki_slices=-1) as tx:
                res = tx.kernel()
                prof = tx.last_profile
                assert tx.corr_backend == backend
                assert tx.used_thc == (backend == "thc")
                t = res.timings
                assert "t_corr_wall" in t and "t_release_x" in t and "t_thc_init" in t
                # Accounted kernel components: t_build (called inside kernel) + t_scf + t_release_x + t_corr_wall.
                t_acct = t["t_build"] + t["t_scf"] + t["t_release_x"] + t["t_corr_wall"]
                t_wall = prof["t_kernel_wall"]
                unattr_pct = 100.0 * abs(t_wall - t_acct) / max(t_wall, 1e-6)
                assert unattr_pct < 2.0, f"{backend}: unattributed={unattr_pct:.2f}% >= 2%"
                assert prof["arena"]["fit_j_cap"] > 0
                assert prof["arena"]["fit_j_hw_corr"] > 0


def test_v8_engine_fp32_subspace_decoupled_arena_and_drpa_diag():
    """TenXC v8-engine FP32 subspace Dyson, decoupled post-SCF arena, FP64 eigh fallback, and lazy dRPA match FP64."""
    mol = _mol_alkane(8, "def2-svp")
    with _env(LOUPDFT_V7_DECOUPLE_CORR_ARENA="0", LOUPDFT_V7_RI_TILED="0"):
        with TenXCV7.v7_2(mol, use_thc=False, ozaki_slices=0, single_switch=None) as tx_ref:
            r_ref = tx_ref.kernel()
    assert r_ref.converged

    for env_map in [
        {"LOUPDFT_V7_DECOUPLE_CORR_ARENA": "1", "LOUPDFT_V7_RI_TILED": "1", "LOUPDFT_V7_DRPA_DIAG": "1"},
        {"LOUPDFT_V7_DECOUPLE_CORR_ARENA": "0", "LOUPDFT_V7_RI_TILED": "0", "LOUPDFT_V7_DRPA_DIAG": "0"},
        # Exercise subspace !f32_ok FP64 fallback + pageable bh_ with LOUPDFT_GTO_STAGE=0 guard:
        {"LOUPDFT_V7_F32_EIGH": "0", "LOUPDFT_V7_RI_TILED": "1", "LOUPDFT_GTO_STAGE": "0"},
    ]:
        with _env(**env_map):
            with TenXCV7.v7_2(mol, use_thc=False, ozaki_slices=-1) as tx:
                r = tx.kernel()
                assert r.converged
                assert abs(r.e_scf - r_ref.e_scf) < 1.0e-8
                uha_at = abs(r.e_tot - r_ref.e_tot) * 1e6 / mol.natm
                assert uha_at <= 0.50, f"env={env_map}: |dE|={uha_at:.4f} uHa/at > 0.50"
                if env_map.get("LOUPDFT_V7_DRPA_DIAG") == "1":
                    assert abs(r.e_drpa_lr - r_ref.e_drpa_lr) * 1e6 / mol.natm <= 0.50

    # Regression test for full-rank (n < 128) eval_dyson_batch_rks_f32 !f32_ok FP64 eigenvalue fallback
    # (exercises d_evals_d lifetime outside sc_prom when LOUPDFT_V7_F32_EIGH=0):
    mol_small = _mol_h2o("def2-svp")
    with _env(LOUPDFT_V7_RI_TILED="0"):
        with TenXCV7.v7_2(mol_small, use_thc=False, ozaki_slices=0, single_switch=None) as tx_sref:
            r_sref = tx_sref.kernel()
    with _env(LOUPDFT_V7_F32_EIGH="0", LOUPDFT_V7_RI_TILED="0"):
        with TenXCV7.v7_2(mol_small, use_thc=False, ozaki_slices=-1) as tx_sf:
            r_sf = tx_sf.kernel()
    assert r_sref.converged and r_sf.converged
    uha_small = abs(r_sf.e_tot - r_sref.e_tot) * 1e6 / mol_small.natm
    assert uha_small <= 0.50, f"H2O full-rank LOUPDFT_V7_F32_EIGH=0 mismatch: {uha_small:.4f} uHa/at"
    assert abs(r_sf.e_c_dyson - r_sref.e_c_dyson) * 1e6 / mol_small.natm <= 0.50

    # Regression test for pageable bh_ (LOUPDFT_GTO_STORE_B_F32=1) with LOUPDFT_GTO_STAGE=0:
    # FP64 exchange must safely force device staging instead of dereferencing pageable host memory on GPU.
    from pyscf import df as pyscf_df

    aux_x = pyscf_df.make_auxmol(mol, auxbasis=pyscf_df.make_auxbasis(mol, mp2fit=True))
    co_small = np.eye(mol.nao, mol.nelectron // 2, dtype=np.float64)
    with _env(LOUPDFT_GTO_STORE_B_F32="0", LOUPDFT_GTO_HOST_B="0"):
        df_ref = DensityFit(mol, aux_x, omega=0.40, compress=1e-6, _require_stored=True)
        try:
            k_ref = df_ref.get_k_factors(co_small)
        finally:
            df_ref.close()
    with _env(LOUPDFT_GTO_STORE_B_F32="1", LOUPDFT_GTO_STAGE="0", LOUPDFT_GTO_HOST_B="0"):
        df_f32 = DensityFit(mol, aux_x, omega=0.40, compress=1e-6, _require_stored=True)
        try:
            k_f32_fp64_polish = df_f32.get_k_factors(co_small)
        finally:
            df_f32.close()
    assert np.max(np.abs(k_f32_fp64_polish - k_ref)) < 1.0e-10



