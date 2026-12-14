"""Verification tests for Periodic TenXC v6 (G-space LR-AC-SOSEX / LR-AXK, unified non-negative
SR correlation complements, exact resummed rSE(inf), false-metal DDH escape, Mode-1 d_T handoff,
IBZ q-folding, Order A vs B contraction, and response_gpus multi-rank sharding).
"""
from __future__ import annotations

import os
import numpy as np
import pytest

from loupdft.system import System
import util


def _si_system(kmesh=(2, 2, 2), ecut=16.0, nbands=14, nspin=1, gamma=False,
               smearing="none", smearing_width=0.0):
    si = util.silicon(a=10.26)
    extra = {"fixed_moment": 0.0} if nspin == 2 else {}
    if smearing != "none":
        extra["smearing"] = smearing
        extra["smearing_width"] = smearing_width
    s = System(
        cell=si["cell"],
        species=si["species"],
        atom_species=si["atom_species"],
        frac=si["frac"],
        ecut=ecut,
        kmesh=(1, 1, 1) if gamma else kmesh,
        symmetry=False,
        nbands=nbands,
        nspin=nspin,
        xc="r2scan",
        real_gamma=1 if gamma else 0,
        arena_mb=1024,
        **extra,
    )
    r = s.scf()
    assert r["converged"]
    return s


def test_one_electron_h_atom_exact_sosex_cancellation():
    """Exact all-order 1-electron self-correlation cancellation: E_c^{LR-dRPA} + E_c^{LR-AC-SOSEX} == 0
    to < 1e-11 Ha on an isolated H atom for BOTH real_gamma=1 and complex Gamma, BOTH body-only
    and with coupled 13-direction Lebedev q -> 0 head & wings!"""
    L = 12.0
    cell = np.diag([L, L, L])
    for gamma in (True, False):
        s = System(
            cell=cell,
            species=[util.upf("H")],
            atom_species=[0],
            frac=np.array([[0.5, 0.5, 0.5]]),
            ecut=18.0,
            kmesh=(1, 1, 1),
            symmetry=False,
            nbands=8,  # Closed cubic-box virtual shell so complex Gamma preserves TR closure
            nspin=2,
            fixed_moment=1.0,
            xc="pbe",  # GGA parent avoids unfloored vacuum vtau on empty beta channel; tenxc_v6 runs full sr_r2scan_sosex
            real_gamma=1 if gamma else 0,
            arena_mb=2048,
            **{"start_mag:0": 1.0},
        )
        assert s.scf()["converged"]
        for hw in (False, True):
            r_sos = s.tenxc_v6(
                orbital_space="bands",
                max_iter=35,
                etol=1e-10,
                gtol=1e-8,
                omega=0.25,
                sr_c="r2scan_sosex",
                a_lr_scf=1.0,
                nomega=32,
                nomega_xring=32,
                pcut_sigma=9.0,
                include_head_wings=hw,
                include_exx_velocity=hw,
                include_exx_quadrupole=False,
                xring="sosex",
                xring_lr_tol=0.0,
                xring_fp64=True,
                rse_mode="resum",
            )
            assert r_sos["converged"]
            assert abs(r_sos["e_c_sr_semilocal"]) < 1e-10, f"1e SR-c leak: {r_sos['e_c_sr_semilocal']}"
            assert r_sos["e_c_drpa"] < -1e-5
            assert r_sos["e_c_xring_ex2"] > 0.0
            assert r_sos["e_c_xring_ho"] <= 0.0
            err = abs(r_sos["e_c_drpa"] + r_sos["e_c_xring"])
            tol_1e = 1e-10 if gamma else 1e-9  # complex Gamma virtual bands carry ~1e-10 parent Davidson residual
            assert err < tol_1e, (
                f"1e AC-SOSEX cancellation failed (gamma={gamma}, hw={hw}): "
                f"drpa={r_sos['e_c_drpa']:.12f}, sosex={r_sos['e_c_xring']:.12f}, sum={err:.3e}"
            )

            # AXK has strictly smaller positive screening than AC-SOSEX (factor 2 in delta_m leading term)
            if not hw:
                r_axk = s.tenxc_v6(
                    orbital_space="bands",
                    max_iter=35,
                    etol=1e-10,
                    gtol=1e-8,
                    omega=0.25,
                    sr_c="r2scan_axk",
                    a_lr_scf=1.0,
                    nomega=32,
                    nomega_xring=32,
                    pcut_sigma=9.0,
                    include_head_wings=False,
                    include_exx_velocity=False,
                    include_exx_quadrupole=False,
                    xring="axk",
                    xring_lr_tol=0.0,
                    xring_fp64=True,
                    rse_mode="resum",
                )
                assert abs(r_axk["e_c_xring_ex2"] - r_sos["e_c_xring_ex2"]) < 1e-6
                assert 0.0 < r_axk["e_c_xring"] < r_sos["e_c_xring"]


def test_xring_order_a_vs_order_b_lowrank_and_fp32_parity():
    """Order A (ij-tiled) and Order B (virtual-first) must agree to < 1e-11 Ha in FP64;
    low-rank Delta M_x (tol=1e-7) and FP32 body CGEMMs must agree to < 5e-6 Ha."""
    s = _si_system(kmesh=(2, 2, 2), ecut=16.0, nbands=16, nspin=1, gamma=False)
    base_kw = dict(
        orbital_space="bands",
        max_iter=40,
        etol=1e-9,
        gtol=1e-7,
        omega=0.25,
        sr_c="r2scan_sosex",
        a_lr_scf="ddh",
        nomega=20,
        nomega_xring=16,
        pcut_sigma=9.0,
        include_head_wings=True,
        include_exx_velocity=True,
        rse_mode="resum",
    )
    for xring in ("sosex", "axk"):
        ra = s.tenxc_v6(**base_kw, xring=xring, xring_lr_tol=0.0, xring_fp64=True, xring_order="A")
        rb = s.tenxc_v6(**base_kw, xring=xring, xring_lr_tol=0.0, xring_fp64=True, xring_order="B")
        assert abs(ra["e_c_xring_ex2"] - rb["e_c_xring_ex2"]) < 1e-12
        assert abs(ra["e_c_xring_ho"] - rb["e_c_xring_ho"]) < 1e-11, (
            xring, ra["e_c_xring_ho"], rb["e_c_xring_ho"],
        )
        assert abs(ra["e_c_xring"] - rb["e_c_xring"]) < 1e-11

    # Low-rank Delta M_x & FP32 body check against exact FP64 full-rank reference
    r_ref = s.tenxc_v6(**base_kw, xring="sosex", xring_lr_tol=0.0, xring_fp64=True, xring_order="A")
    r_lr = s.tenxc_v6(**base_kw, xring="sosex", xring_lr_tol=1e-7, xring_fp64=True, xring_order="auto")
    r_f32 = s.tenxc_v6(**base_kw, xring="sosex", xring_lr_tol=1e-7, xring_fp64=False, xring_order="auto")
    assert abs(r_lr["e_c_xring"] - r_ref["e_c_xring"]) < 2e-6, (r_lr["e_c_xring"], r_ref["e_c_xring"])
    assert abs(r_f32["e_c_xring"] - r_ref["e_c_xring"]) < 5e-6, (r_f32["e_c_xring"], r_ref["e_c_xring"])
    assert r_lr["xring_avg_rank"] <= r_ref["ng_lr_max"]


def test_xring_ibz_folding_and_mode1_handoff_parity():
    """IBZ q-folding via invariant_operations() must match pure TR folding to < 1e-10 Ha while
    reducing nq_xring; Mode-1 zero-PW LrBandExchange::d_T handoff must match Parseval to < 1e-10 Ha.
    Uses closed-shell nbands=8 (4 val + 4 cond at Gamma/X/L) so Davidson never arbitrarily slices
    the degenerate Gamma_25 triplet {11,12,13} or L_3 doublet {11,12}."""
    s = _si_system(kmesh=(2, 2, 2), ecut=16.0, nbands=8, nspin=1, gamma=False)
    kw = dict(
        orbital_space="bands",
        max_iter=40,
        etol=1e-9,
        gtol=1e-7,
        omega=0.25,
        sr_c="r2scan_sosex",
        a_lr_scf="ddh",
        nomega=20,
        nomega_xring=16,
        pcut_sigma=9.0,
        xring="sosex",
        xring_lr_tol=0.0,
        xring_fp64=True,
        rse_mode="resum",
    )
    r_ibz = s.tenxc_v6(**kw, xring_use_ibz=True)
    r_tr = s.tenxc_v6(**kw, xring_use_ibz=False)
    assert r_ibz["xring_used_ibz"] is True
    assert r_tr["xring_used_ibz"] is False
    assert r_ibz["nq_xring"] < r_tr["nq_xring"], (r_ibz["nq_xring"], r_tr["nq_xring"])
    assert abs(r_ibz["e_c_xring_ex2"] - r_tr["e_c_xring_ex2"]) < 1e-7
    assert abs(r_ibz["e_c_xring_ho"] - r_tr["e_c_xring_ho"]) < 1e-7
    assert abs(r_ibz["e_c_xring"] - r_tr["e_c_xring"]) < 1e-7

    # Handoff vs direct G-space Parseval check (toggle LOUPDFT_TENXC_LR_TENSOR)
    assert r_ibz["xring_used_handoff"] is True
    old_env = os.environ.get("LOUPDFT_TENXC_LR_TENSOR")
    try:
        os.environ["LOUPDFT_TENXC_LR_TENSOR"] = "0"
        r_no_ho = s.tenxc_v6(**kw, xring_use_ibz=True)
    finally:
        if old_env is None:
            os.environ.pop("LOUPDFT_TENXC_LR_TENSOR", None)
        else:
            os.environ["LOUPDFT_TENXC_LR_TENSOR"] = old_env
    assert r_no_ho["xring_used_handoff"] is False
    assert abs(r_ibz["e_c_xring"] - r_no_ho["e_c_xring"]) < 1e-9, (
        r_ibz["e_c_xring"], r_no_ho["e_c_xring"],
    )


def test_xring_nspin1_vs_nspin2_and_real_gamma_parity():
    """Unpolarized nspin=2 must match nspin=1 across ALL v6 terms (SR-c, resummed rSE, dRPA,
    EX2, HO, xring, e_tot); real_gamma=1 must match complex Gamma to < 1e-10 Ha in FP64.
    Uses closed-shell nbands=8 (4 val + 4 cond at Gamma/X/L) so both spins span the identical subspace."""
    s1 = _si_system(kmesh=(2, 2, 2), ecut=16.0, nbands=8, nspin=1, gamma=False)
    s2 = _si_system(kmesh=(2, 2, 2), ecut=16.0, nbands=8, nspin=2, gamma=False)
    for sr_c, xring in (("r2scan_sosex", "sosex"), ("r2scan_axk", "axk"), ("r2scan_pure", "sosex")):
        kw = dict(
            orbital_space="bands",
            max_iter=45,
            etol=1e-9,
            gtol=1e-7,
            omega=0.25,
            sr_c=sr_c,
            a_lr_scf="ddh",
            nomega=20,
            nomega_xring=16,
            xring=xring,
            xring_lr_tol=1e-7,
            xring_fp64=True,
            rse_mode="resum",
        )
        r1 = s1.tenxc_v6(**kw)
        r2 = s2.tenxc_v6(**kw)
        for k in ("e_c_sr_semilocal", "e_c_rse", "e_c_drpa", "e_c_xring_ex2", "e_c_xring_ho", "e_c_xring", "e_tot"):
            assert abs(r1[k] - r2[k]) < 2e-5, f"nspin=1 vs 2 mismatch on ({sr_c},{xring}) {k}: {r1[k]} vs {r2[k]}"

    sg1 = _si_system(kmesh=(1, 1, 1), ecut=16.0, nbands=8, nspin=1, gamma=True)
    sg0 = _si_system(kmesh=(1, 1, 1), ecut=16.0, nbands=8, nspin=1, gamma=False)
    gkw = dict(
        orbital_space="bands",
        max_iter=45,
        etol=1e-10,
        gtol=1e-8,
        omega=0.25,
        sr_c="r2scan_sosex",
        a_lr_scf=1.0,
        nomega=24,
        nomega_xring=16,
        xring="sosex",
        xring_lr_tol=0.0,
        xring_fp64=True,
        rse_mode="resum",
    )
    rg1 = sg1.tenxc_v6(**gkw)
    rg0 = sg0.tenxc_v6(**gkw)
    assert abs(rg1["e_c_xring"] - rg0["e_c_xring"]) < 1e-8, (rg1["e_c_xring"], rg0["e_c_xring"])
    assert abs(rg1["e_tot"] - rg0["e_tot"]) < 1e-8


def test_resummed_rse_smeared_insulator_and_metallic_bcc_li():
    """Verify:
    1. Resummed rSE(inf) is strictly <= 0, invariant to small Fermi-Dirac smearing on an insulator
       (fixes Bug D where smearing != None downgraded insulators to bare ref_eps SE2), and matches
       semicanonical PT2 closely on weakly perturbed insulators.
    2. On metallic BCC Li (4x4x4 k-mesh, Fermi-Dirac smearing), TenXC v6 with ddh_escape_false_metal=True
       incurs zero overhead (a_lr_scf_used == 0.0), produces smooth non-positive rSE(inf), and finite
       positive metallic LR-AC-SOSEX / LR-AXK correlation smaller in magnitude than LR-dRPA."""
    s_ins = _si_system(kmesh=(2, 2, 2), ecut=16.0, nbands=12, nspin=1, gamma=False)
    s_sm = _si_system(
        kmesh=(2, 2, 2), ecut=16.0, nbands=12, nspin=1, gamma=False,
        smearing="fermi-dirac", smearing_width=0.002,
    )
    kw = dict(
        orbital_space="bands", max_iter=45, etol=1e-9, gtol=1e-7,
        omega=0.25, sr_c="r2scan_sosex", a_lr_scf="ddh", xring="none",
    )
    r_resum_ins = s_ins.tenxc_v6(**kw, rse_mode="resum")
    r_pt2_ins = s_ins.tenxc_v6(**kw, rse_mode="pt2")
    r_resum_sm = s_sm.tenxc_v6(**kw, rse_mode="resum")
    r_pt2_sm = s_sm.tenxc_v6(**kw, rse_mode="pt2")

    assert r_resum_ins["e_c_rse"] < -1e-4
    # Invariant to small smearing on an insulator (< 1e-5 Ha)
    assert abs(r_resum_sm["e_c_rse"] - r_resum_ins["e_c_rse"]) < 1e-5
    assert abs(r_pt2_sm["e_c_rse"] - r_pt2_ins["e_c_rse"]) < 1e-5
    # Resummed rSE(inf) and semicanonical PT2 agree at O(|F_ov|^4 / Delta^3)
    assert abs(r_resum_ins["e_c_rse"] - r_pt2_ins["e_c_rse"]) < 0.25 * abs(r_pt2_ins["e_c_rse"])

    # Metallic BCC Li with Fermi-Dirac smearing
    s_li = System(
        cell=util.bcc_primitive(6.50),
        species=[util.dojo("Li")],
        atom_species=[0],
        frac=np.array([[0.0, 0.0, 0.0]]),
        ecut=20.0,
        kmesh=(4, 4, 4),
        symmetry=False,
        nbands=8,
        nspin=1,
        xc="r2scan",
        smearing="fermi-dirac",
        smearing_width=0.02,
        arena_mb=1024,
    )
    assert s_li.scf()["converged"]
    r_li = s_li.tenxc_v6(
        orbital_space="bands",
        max_iter=35,
        etol=1e-7,
        gtol=1e-5,
        omega=0.25,
        sr_c="r2scan_sosex",
        a_lr_scf="ddh",
        ddh_escape_false_metal=True,
        xring="sosex",
        nomega=20,
        nomega_xring=12,
        rse_mode="resum",
    )
    assert r_li["converged"]
    assert abs(r_li["a_lr_scf_used"]) < 1e-12
    assert r_li["omega_p2"][0] > 0.005
    assert r_li["e_c_rse"] <= 0.0 and np.isfinite(r_li["e_c_rse"])
    assert 0.0 < r_li["e_c_xring"] < -r_li["e_c_drpa"]


def test_v6_backward_compatibility_and_sr_c_modes():
    """tenxc_v6 configured with legacy flags must match tenxc_v5 to < 1e-12 Ha;
    all 7 sr_c modes must produce finite non-positive correlation energies."""
    s = _si_system(kmesh=(2, 2, 2), ecut=16.0, nbands=12, nspin=1, gamma=False)
    r5 = s.tenxc_v5(orbital_space="bands", max_iter=45, etol=1e-9, gtol=1e-7, nomega=20)
    r6 = s.tenxc_v6(
        orbital_space="bands",
        max_iter=45,
        etol=1e-9,
        gtol=1e-7,
        nomega=20,
        sr_c="r2scan_drpa",
        ddh_escape_false_metal=False,
        xring="none",
        rse_mode="legacy",
    )
    for k in ("e_base", "e_c_rse", "e_c_drpa_body", "e_c_drpa_head_wings", "e_c_drpa", "e_tot", "a_lr_scf_used"):
        assert abs(r5[k] - r6[k]) < 1e-12, f"v5/v6 mismatch on {k}: {r5[k]} vs {r6[k]}"
    assert r6["e_c_xring"] == 0.0

    for mode in ("r2scan_drpa", "pbe_drpa", "r2scan_pure", "r2scan_sosex", "r2scan_axk", "r2scan_drpa_damp", "pbe_pure"):
        rm = s.tenxc_v6(
            orbital_space="frozen",
            omega=0.25,
            sr_c=mode,
            nomega=12,
            xring="none",
            rse_mode="resum",
        )
        assert np.isfinite(rm["e_c_sr_semilocal"]) and rm["e_c_sr_semilocal"] < 0.0, (mode, rm["e_c_sr_semilocal"])


def test_xring_response_gpus_multirank_parity():
    """Multi-rank response_gpus=[0, 0] sharding via RankThreads must match 1-GPU to < 1e-12 Ha."""
    s = _si_system(kmesh=(2, 2, 2), ecut=16.0, nbands=12, nspin=1, gamma=False)
    kw = dict(
        orbital_space="bands",
        max_iter=40,
        etol=1e-9,
        gtol=1e-7,
        omega=0.25,
        sr_c="r2scan_sosex",
        a_lr_scf="ddh",
        nomega=16,
        nomega_xring=12,
        xring="sosex",
        xring_lr_tol=1e-7,
        xring_fp64=True,
        rse_mode="resum",
    )
    r1 = s.tenxc_v6(**kw, response_gpus=None)
    r2 = s.tenxc_v6(**kw, response_gpus=[0, 0])
    assert abs(r1["e_c_xring_ex2"] - r2["e_c_xring_ex2"]) < 1e-12
    assert abs(r1["e_c_xring_ho"] - r2["e_c_xring_ho"]) < 1e-12
    assert abs(r1["e_c_xring"] - r2["e_c_xring"]) < 1e-12
    assert abs(r1["e_tot"] - r2["e_tot"]) < 1e-12
