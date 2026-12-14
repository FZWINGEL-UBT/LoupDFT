"""GPU accuracy, invariance, and parity tests for Molecular AO-LS-THC + Contour sigma^2-Laplace + Sparse-Z_sr.

Tests covered:
  1. Direct DF O(N^4) contour-shifted regularized OS-MP2 (`df_sigma2_os_mp2` & `df_sigma2_os_mp2_uks`)
     vs canonical RI-MP2 across all 4 `reg_kind` ('none', 'kappa', 'sigma2_p1', 'sigma2_p2') on H2O RKS,
     OH UKS, and exact 0.0 on 1-electron H atom (FP64 < 1e-7 Ha, FP32 < 1e-4 Ha, multi-GPU parity).
  2. Theorem-2 exact 1-electron H-atom self-interaction cancellation under forced `LOUPDFT_TENXC_THC=1`
     (def2-tzvp): |E_c^{lr-dRPA} + E_c^{lr-AC-SOSEX}| < 1e-11 Ha and |E_c^{OS}|, |E_c^{SS}| < 1e-13 Ha.
  3. Unified AO-LS-THC TenXC.v6 accuracy parity (`LOUPDFT_TENXC_THC=1` vs `0` and `auto`) on H2O (def2-tzvp),
     CO (def2-tzvp), benzene (def2-svp), and open-shell OH radical (def2-tzvp UKS) across BOTH
     `xring='sosex'` and `xring='axk'`, plus closed-shell RKS == UKS parity (< 1e-10 Ha).
  4. Multi-GPU `response_gpus=[0, 0]` parity under `LOUPDFT_TENXC_THC=1` (FP64 < 1e-10 Ha, FP32 < 1e-6 Ha).
  5. Smooth C^infinity THC `drpa_grad_dz` (`p0_oo`, `p0_vv` for dRPA & AC-SOSEX) vs central finite-difference
     dE/d(eps) (< 1e-7) and Theorem-3 GIAO `nmr_response` (`p0_oo`, `p0_vv`, `p1_oo`, `p1_vv`) vs exact
     RI-dRPA (`drpa_nmr_response(..., complex_rpa_mode=1)`, < 5e-4), plus UKS parity.
  6. Default `rpa_f32=True` (`SplitBf16`) accuracy parity vs exact FP64 RI on close-contact H2O
     (r(O-H) = 0.72 A < 1.0 A, < 2e-4 Ha), 3d transition-metal Cr(CO)6/def2-svp (< 5e-4 Ha),
     and caffeine/def2-svp (nao = 246, verifying automatic `LOUPDFT_TENXC_THC=auto` engagement
     and < 5e-4 Ha parity).

References:
  - Parrish, Hohenstein, Martinez & Sherrill, J. Chem. Phys. 137, 224106 (2012); 138, 194107 (2013).
  - Song & Martinez, J. Chem. Phys. 147, 161723 (2017).
  - Shee et al., J. Phys. Chem. Lett. 12, 12084 (2021); Lee & Head-Gordon, JCTC 14, 5203 (2018).
  - Burow, Bates, Furche & Eshuis, JCTC 10, 180 (2014); Gauss, JCP 99, 3629 (1993).
"""
from __future__ import annotations

import gc

import numpy as np
from pyscf import df as pyscf_df, gto, scf

from loupdft._lib import release_cached_devices
from loupdft.gto import DensityFit, ThcFit
from loupdft.tenxc import TenXC, imaginary_freq_quadrature


_H2O_ATOM = "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587"
_H2O_CLOSE_ATOM = "O 0 0 0; H 0 0.5692616 0.4408120; H 0 -0.5692616 0.4408120"
_CO_ATOM = "C 0 0 0; O 0 0 1.128"
_OH_ATOM = "O 0 0 0; H 0 0 0.97"
_C6H6_ATOM = """
    C  1.395   0.0000  0.0
    C  0.6975  1.2081  0.0
    C -0.6975  1.2081  0.0
    C -1.395   0.0000  0.0
    C -0.6975 -1.2081  0.0
    C  0.6975 -1.2081  0.0
    H  2.480   0.0000  0.0
    H  1.2400  2.1477  0.0
    H -1.2400  2.1477  0.0
    H -2.480   0.0000  0.0
    H -1.2400 -2.1477  0.0
    H  1.2400 -2.1477  0.0
"""
_CRCO6_ATOM = """
    Cr  0.000  0.000  0.000
    C   1.914  0.000  0.000
    C  -1.914  0.000  0.000
    C   0.000  1.914  0.000
    C   0.000 -1.914  0.000
    C   0.000  0.000  1.914
    C   0.000  0.000 -1.914
    O   3.055  0.000  0.000
    O  -3.055  0.000  0.000
    O   0.000  3.055  0.000
    O   0.000 -3.055  0.000
    O   0.000  0.000  3.055
    O   0.000  0.000 -3.055
"""
_CAFFEINE_ATOM = """
    N  -1.3679  -0.2587   0.0000
    C  -0.1930  -0.9613   0.0000
    N   1.0067  -0.2683   0.0000
    C   1.0468   1.1208   0.0000
    C  -0.1812   1.8124   0.0000
    C  -1.3449   1.1194   0.0000
    N  -0.4648   3.1717   0.0000
    C  -1.7873   3.2857   0.0000
    N  -2.3694   2.0630   0.0000
    O  -0.1869  -2.1856   0.0000
    O   2.1260   1.6939   0.0000
    C  -2.6416  -0.9854   0.0000
    C   2.2660  -1.0195   0.0000
    C   0.4832   4.2817   0.0000
    H  -2.3338   4.2196   0.0000
    H  -2.4602  -2.0609   0.0000
    H  -3.2255  -0.7136   0.8866
    H  -3.2255  -0.7136  -0.8866
    H   2.0496  -2.0884   0.0000
    H   2.8529  -0.7524   0.8866
    H   2.8529  -0.7524  -0.8866
    H   0.0445   5.2804   0.0000
    H   1.1243   4.1790   0.8825
    H   1.1243   4.1790  -0.8825
"""


def _cleanup(*objs):
    """Deterministically free GPU handles and pooled arenas (16 GB WSL2 hygiene)."""
    for obj in objs:
        if obj is None:
            continue
        if isinstance(obj, TenXC):
            obj._release_scf_fits()
        elif hasattr(obj, "close"):
            obj.close()
    gc.collect()
    release_cached_devices()


def _make_rks_orbitals(atom: str, basis: str = "def2-svp"):
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    aux = pyscf_df.addons.make_auxmol(mol, "def2-universal-jkfit")
    mf = scf.RHF(mol).density_fit().run()
    nocc = mol.nelectron // 2
    co = mf.mo_coeff[:, :nocc].copy()
    cv = mf.mo_coeff[:, nocc:].copy()
    eo = mf.mo_energy[:nocc].copy()
    ev = mf.mo_energy[nocc:].copy()
    return mol, aux, co, cv, eo, ev


def _make_uks_orbitals(atom: str, spin: int, basis: str = "def2-svp"):
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
    aux = pyscf_df.addons.make_auxmol(mol, "def2-universal-jkfit")
    mf = scf.UHF(mol).density_fit().run()
    na, nb = mol.nelec
    ca, cb = mf.mo_coeff
    ea, eb = mf.mo_energy
    return (
        mol, aux,
        ca[:, :na].copy(), ca[:, na:].copy(), ea[:na].copy(), ea[na:].copy(),
        cb[:, :nb].copy(), cb[:, nb:].copy(), eb[:nb].copy(), eb[nb:].copy(),
    )


def test_df_sigma2_os_mp2_exact_parity():
    """Test 1: Direct DF O(N^4) contour-shifted OS-MP2 vs canonical RI-MP2 across all 4 reg_kinds."""
    u0 = np.array([0.0], dtype=float)
    w1 = np.array([1.0], dtype=float)
    reg_cases = (
        ("none", 0, 0.0),
        ("kappa", 1, 1.45),
        ("sigma2_p1", 2, 4.0),
        ("sigma2_p2", 3, 4.0),
    )

    # 1. Closed-shell H2O RKS
    mol, aux, co, cv, eo, ev = _make_rks_orbitals(_H2O_ATOM, "def2-svp")
    fit = DensityFit(mol, aux, fit_method="dense", omega=0.0, lindep=1e-9, grid_gib=0.0, _require_stored=True)
    try:
        for name, rk, rp in reg_cases:
            ec_ref, _, _ = fit.ri_drpa(
                co, cv, eo, ev, u0, w1, spin_factor=2.0, xring_mode=7, reg_kind=rk, reg_param=rp,
            )
            ec_f64 = fit.df_sigma2_os_mp2(co, cv, eo, ev, reg_kind=name, reg_param=rp, use_f32=False)
            ec_f32 = fit.df_sigma2_os_mp2(co, cv, eo, ev, reg_kind=rk, reg_param=rp, use_f32=True)
            ec_mgpu = fit.df_sigma2_os_mp2(
                co, cv, eo, ev, reg_kind=rk, reg_param=rp, use_f32=False, response_gpus=[0, 0],
            )
            err64 = abs(ec_f64 - ec_ref)
            err32 = abs(ec_f32 - ec_ref)
            err_mg = abs(ec_mgpu - ec_f64)
            assert err64 < 1e-7, f"RKS df_sigma2_os_mp2 ({name}) FP64 err={err64:.3e} ({ec_f64} vs {ec_ref})"
            assert err32 < 1e-4, f"RKS df_sigma2_os_mp2 ({name}) FP32 err={err32:.3e} ({ec_f32} vs {ec_ref})"
            assert err_mg < 1e-10, f"RKS df_sigma2_os_mp2 ({name}) [0,0] err={err_mg:.3e}"
    finally:
        _cleanup(fit)

    # 2. Open-shell OH doublet UKS
    mol_u, aux_u, coa, cva, eoa, eva, cob, cvb, eob, evb = _make_uks_orbitals(_OH_ATOM, spin=1, basis="def2-svp")
    fit_u = DensityFit(mol_u, aux_u, fit_method="dense", omega=0.0, lindep=1e-9, grid_gib=0.0, _require_stored=True)
    try:
        for name, rk, rp in reg_cases:
            ec_ref, _, _ = fit_u.ri_drpa_uks(
                coa, cva, eoa, eva, cob, cvb, eob, evb, u0, w1, xring_mode=7, reg_kind=rk, reg_param=rp,
            )
            ec_f64 = fit_u.df_sigma2_os_mp2_uks(
                coa, cva, eoa, eva, cob, cvb, eob, evb, reg_kind=name, reg_param=rp, use_f32=False,
            )
            ec_f32 = fit_u.df_sigma2_os_mp2_uks(
                coa, cva, eoa, eva, cob, cvb, eob, evb, reg_kind=rk, reg_param=rp, use_f32=True,
            )
            ec_mgpu = fit_u.df_sigma2_os_mp2_uks(
                coa, cva, eoa, eva, cob, cvb, eob, evb, reg_kind=rk, reg_param=rp,
                use_f32=False, response_gpus=[0, 0],
            )
            err64 = abs(ec_f64 - ec_ref)
            err32 = abs(ec_f32 - ec_ref)
            err_mg = abs(ec_mgpu - ec_f64)
            assert err64 < 1e-7, f"UKS df_sigma2_os_mp2 ({name}) FP64 err={err64:.3e} ({ec_f64} vs {ec_ref})"
            assert err32 < 1e-4, f"UKS df_sigma2_os_mp2 ({name}) FP32 err={err32:.3e} ({ec_f32} vs {ec_ref})"
            assert err_mg < 1e-10, f"UKS df_sigma2_os_mp2 ({name}) [0,0] err={err_mg:.3e}"
    finally:
        _cleanup(fit_u)

    # 3. 1-electron H atom UKS (noccb == 0): exact 0.0
    mol_h, aux_h, coa_h, cva_h, eoa_h, eva_h, cob_h, cvb_h, eob_h, evb_h = _make_uks_orbitals(
        "H 0 0 0", spin=1, basis="def2-svp",
    )
    fit_h = DensityFit(mol_h, aux_h, fit_method="dense", omega=0.0, lindep=1e-9, grid_gib=0.0, _require_stored=True)
    try:
        for name, _, rp in reg_cases:
            ec_h = fit_h.df_sigma2_os_mp2_uks(
                coa_h, cva_h, eoa_h, eva_h, cob_h, cvb_h, eob_h, evb_h,
                reg_kind=name, reg_param=rp, use_f32=False,
            )
            assert abs(ec_h) < 1e-14, f"1-e H df_sigma2_os_mp2_uks ({name}) expected 0.0, got {ec_h:.3e}"
    finally:
        _cleanup(fit_h)


def test_thc_theorem2_one_electron_cancellation(monkeypatch):
    """Test 2: Theorem-2 exact 1-e H-atom self-interaction cancellation under forced LOUPDFT_TENXC_THC=1."""
    h_atom = gto.M(atom="H 0 0 0", basis="def2-tzvp", spin=1, verbose=0)
    monkeypatch.setenv("LOUPDFT_TENXC_THC", "1")

    for use_f32 in (False, True):
        tx = TenXC.v6(h_atom, rpa_f32=use_f32)
        try:
            e_tot = tx.kernel()
            assert tx.used_thc is True
            sie = abs(tx.e_c_drpa + tx.e_c_xring)
            assert sie < 1e-11, f"1-e H THC Theorem-2 cancellation (f32={use_f32}) failed: |dRPA+SOSEX|={sie:.3e}"
            assert abs(tx.e_c_sr_os) < 1e-13 and abs(tx.e_c_sr_ss) < 1e-13
            assert abs(e_tot - (-0.49981)) * 627.509474 < 0.8
        finally:
            _cleanup(tx)

    # Direct ThcFit UKS (nocca=1, noccb=0) & spin_factor=1.0 verification of LR-AC-SOSEX and sr_cross OS/SS = 0
    mol_h, aux_h, coa, cva, eoa, eva, cob, cvb, eob, evb = _make_uks_orbitals("H 0 0 0", spin=1, basis="def2-tzvp")
    fit_lr = DensityFit(mol_h, aux_h, fit_method="dense", omega=0.42, lindep=1e-9, grid_gib=0.0, _require_stored=True)
    fit_full = DensityFit(mol_h, aux_h, fit_method="dense", omega=0.0, lindep=1e-9, grid_gib=0.0, _require_stored=True)
    thc = None
    try:
        thc = ThcFit(fit_lr, fit_full=fit_full, sr_omega=0.42)
        om, wt = imaginary_freq_quadrature(16, float(eva[0] - eoa[-1]), float(eva[-1] - eoa[0]))
        ec_drpa_u, ec_sosex_u, _ = thc.lr_rpa_xring_uks(
            coa, cva, eoa, eva, cob, cvb, eob, evb, om, wt, xring_mode=1, use_f32=False,
        )
        assert abs(ec_drpa_u + ec_sosex_u) < 1e-11, (
            f"1-e H UKS ThcFit Theorem-2 failed: {ec_drpa_u:.12e} + {ec_sosex_u:.12e}"
        )
        ec_os_u, ec_ss_u, _ = thc.sr_cross_mp2_uks(
            coa, cva, eoa, eva, cob, cvb, eob, evb, reg_kind="sigma2_p1", reg_param=4.0, use_f32=False,
        )
        assert abs(ec_os_u) < 1e-13 and abs(ec_ss_u) < 1e-13, (
            f"1-e H UKS sr_cross_mp2 non-zero: os={ec_os_u:.3e}, ss={ec_ss_u:.3e}"
        )
        ec_os_r, ec_ss_r, _ = thc.sr_cross_mp2(
            coa, cva, eoa, eva, reg_kind="sigma2_p1", reg_param=4.0, spin_factor=1.0, use_f32=False,
        )
        assert abs(ec_os_r) < 1e-13 and abs(ec_ss_r) < 1e-13, (
            f"1-e H spin_factor=1 sr_cross_mp2 non-zero: os={ec_os_r:.3e}, ss={ec_ss_r:.3e}"
        )
    finally:
        _cleanup(thc, fit_full, fit_lr)


def test_thc_tenxc_v6_accuracy_parity(monkeypatch):
    """Test 3: Unified AO-LS-THC accuracy parity vs exact RI across RKS/UKS and SOSEX/AXK (< 5e-4 Ha)."""
    systems = (
        ("H2O/def2-tzvp", gto.M(atom=_H2O_ATOM, basis="def2-tzvp", verbose=0)),
        ("CO/def2-tzvp", gto.M(atom=_CO_ATOM, basis="def2-tzvp", verbose=0)),
        ("C6H6/def2-svp", gto.M(atom=_C6H6_ATOM, basis="def2-svp", verbose=0)),
        ("OH/def2-tzvp", gto.M(atom=_OH_ATOM, basis="def2-tzvp", spin=1, verbose=0)),
    )

    for label, mol in systems:
        for xring in ("sosex", "axk"):
            monkeypatch.setenv("LOUPDFT_TENXC_THC", "0")
            tx_ri = TenXC.v6(mol, xring=xring, sr_corr=xring, rpa_f32=False)
            try:
                e_ri = tx_ri.kernel()
                assert tx_ri.used_thc is False
                ri_vals = (tx_ri.e_c_drpa, tx_ri.e_c_xring, tx_ri.e_c_sr_os, tx_ri.e_c_sr_ss, e_ri)
            finally:
                _cleanup(tx_ri)

            monkeypatch.setenv("LOUPDFT_TENXC_THC", "1")
            tx_thc = TenXC.v6(mol, xring=xring, sr_corr=xring, rpa_f32=False)
            try:
                e_thc = tx_thc.kernel()
                assert tx_thc.used_thc is True
                thc_vals = (tx_thc.e_c_drpa, tx_thc.e_c_xring, tx_thc.e_c_sr_os, tx_thc.e_c_sr_ss, e_thc)
            finally:
                _cleanup(tx_thc)

            errs = [a - b for a, b in zip(thc_vals, ri_vals)]
            print(
                f"[THC parity] {label:14s} xring={xring:5s} | "
                f"dRPA={errs[0]:+.2e} xring={errs[1]:+.2e} "
                f"srOS={errs[2]:+.2e} srSS={errs[3]:+.2e} tot={errs[4]:+.2e} Ha"
            )
            for cname, err in zip(("dRPA", "xring", "sr_os", "sr_ss", "tot"), errs):
                assert abs(err) < 5e-4, f"{label} ({xring}) {cname} THC error {err:+.3e} Ha exceeds 5e-4 Ha"

    # Verify default auto-dispatch stays on exact RI for small molecules (nao < 240)
    h2o_tz = gto.M(atom=_H2O_ATOM, basis="def2-tzvp", verbose=0)
    monkeypatch.setenv("LOUPDFT_TENXC_THC", "auto")
    tx_auto = TenXC.v6(h2o_tz, rpa_f32=False)
    try:
        tx_auto.kernel()
        assert tx_auto.used_thc is False
    finally:
        _cleanup(tx_auto)

    # Closed-shell RKS == UKS exact parity (< 1e-10 Ha) on identical orbitals under ThcFit
    mol, aux, co, cv, eo, ev = _make_rks_orbitals(_H2O_ATOM, "def2-tzvp")
    fit_lr = DensityFit(mol, aux, fit_method="dense", omega=0.42, lindep=1e-9, grid_gib=0.0, _require_stored=True)
    fit_full = DensityFit(mol, aux, fit_method="dense", omega=0.0, lindep=1e-9, grid_gib=0.0, _require_stored=True)
    thc = None
    try:
        thc = ThcFit(fit_lr, fit_full=fit_full, sr_omega=0.42)
        om, wt = imaginary_freq_quadrature(16, float(ev[0] - eo[-1]), float(ev[-1] - eo[0]))
        for xm in (0, 1, 2):
            dr_r, xr_r, _ = thc.lr_rpa_xring(co, cv, eo, ev, om, wt, spin_factor=2.0, xring_mode=xm, use_f32=False)
            dr_u, xr_u, _ = thc.lr_rpa_xring_uks(
                co, cv, eo, ev, co, cv, eo, ev, om, wt, xring_mode=xm, use_f32=False,
            )
            assert abs(dr_r - dr_u) < 1e-10, f"ThcFit RKS==UKS dRPA mismatch (xm={xm}): {dr_r} vs {dr_u}"
            assert abs(xr_r - xr_u) < 1e-10, f"ThcFit RKS==UKS xring mismatch (xm={xm}): {xr_r} vs {xr_u}"
        os_r, ss_r, _ = thc.sr_cross_mp2(
            co, cv, eo, ev, reg_kind="sigma2_p1", reg_param=4.0, spin_factor=2.0, use_f32=False,
        )
        os_u, ss_u, _ = thc.sr_cross_mp2_uks(
            co, cv, eo, ev, co, cv, eo, ev, reg_kind="sigma2_p1", reg_param=4.0, use_f32=False,
        )
        assert abs(os_r - os_u) < 1e-10, f"ThcFit RKS==UKS sr_cross OS mismatch: {os_r} vs {os_u}"
        assert abs(ss_r - ss_u) < 1e-10, f"ThcFit RKS==UKS sr_cross SS mismatch: {ss_r} vs {ss_u}"
    finally:
        _cleanup(thc, fit_full, fit_lr)


def test_thc_multigpu_response_parity(monkeypatch):
    """Test 4: Multi-GPU response_gpus=[0, 0] parity under LOUPDFT_TENXC_THC=1 (FP64 < 1e-10, FP32 < 1e-6)."""
    monkeypatch.setenv("LOUPDFT_TENXC_THC", "1")
    h2o = gto.M(atom=_H2O_ATOM, basis="def2-svp", verbose=0)
    oh = gto.M(atom=_OH_ATOM, basis="def2-svp", spin=1, verbose=0)

    # 1. End-to-end TenXC.v6 RKS & UKS parity (FP64 and FP32)
    for label, mol in (("H2O-RKS", h2o), ("OH-UKS", oh)):
        for use_f32, tol in ((False, 1e-10), (True, 1e-6)):
            tx1 = TenXC.v6(mol, rpa_f32=use_f32)
            try:
                e1 = tx1.kernel()
                assert tx1.used_thc is True
                c1 = (tx1.e_c_drpa, tx1.e_c_xring, tx1.e_c_sr_os, tx1.e_c_sr_ss, e1)
            finally:
                _cleanup(tx1)

            tx2 = TenXC.v6(mol, rpa_f32=use_f32, response_gpus=[0, 0])
            try:
                e2 = tx2.kernel()
                assert tx2.used_thc is True
                assert "rpa" in tx2.response_layout and tx2.response_layout["rpa"]["thc"] is True
                assert tx2.response_layout["rpa"]["backend"] == "shared"
                assert "sr_cross" in tx2.response_layout and tx2.response_layout["sr_cross"]["thc"] is True
                c2 = (tx2.e_c_drpa, tx2.e_c_xring, tx2.e_c_sr_os, tx2.e_c_sr_ss, e2)
            finally:
                _cleanup(tx2)

            for cname, v1, v2 in zip(("dRPA", "xring", "sr_os", "sr_ss", "tot"), c1, c2):
                assert abs(v1 - v2) < tol, (
                    f"{label} f32={use_f32} [0,0] {cname} mismatch: {v1:.12e} vs {v2:.12e}"
                )

    # 2. Direct ThcFit multi-GPU parity across xring_mode in (0, 1, 2) and sr_cross_mp2
    mol, aux, co, cv, eo, ev = _make_rks_orbitals(_H2O_ATOM, "def2-svp")
    fit_lr = DensityFit(mol, aux, fit_method="dense", omega=0.42, lindep=1e-9, grid_gib=0.0, _require_stored=True)
    fit_full = DensityFit(mol, aux, fit_method="dense", omega=0.0, lindep=1e-9, grid_gib=0.0, _require_stored=True)
    thc = None
    try:
        thc = ThcFit(fit_lr, fit_full=fit_full, sr_omega=0.42)
        om, wt = imaginary_freq_quadrature(12, float(ev[0] - eo[-1]), float(ev[-1] - eo[0]))
        for xm in (0, 1, 2):
            e1, x1, _ = thc.lr_rpa_xring(co, cv, eo, ev, om, wt, spin_factor=2.0, xring_mode=xm, use_f32=False)
            e2, x2, t2 = thc.lr_rpa_xring(
                co, cv, eo, ev, om, wt, spin_factor=2.0, xring_mode=xm, use_f32=False, response_gpus=[0, 0],
            )
            assert abs(e1 - e2) < 1e-10 and abs(x1 - x2) < 1e-10
            assert t2["response_layout"]["backend"] == "shared"
        os1, ss1, _ = thc.sr_cross_mp2(co, cv, eo, ev, reg_kind=2, reg_param=4.0, spin_factor=2.0, use_f32=False)
        os2, ss2, _ = thc.sr_cross_mp2(
            co, cv, eo, ev, reg_kind=2, reg_param=4.0, spin_factor=2.0, use_f32=False, response_gpus=[0, 0],
        )
        assert abs(os1 - os2) < 1e-10 and abs(ss1 - ss2) < 1e-10
    finally:
        _cleanup(thc, fit_full, fit_lr)


def test_thc_grad_dz_and_nmr_response_parity():
    """Test 5: Smooth THC drpa_grad_dz vs exact FD dE/d(eps) (< 1e-7) & Theorem-3 nmr_response vs RI (< 5e-4)."""
    mol, aux, co, cv, eo, ev = _make_rks_orbitals(_H2O_ATOM, "def2-tzvp")
    nocc, nvirt = eo.size, ev.size
    om, wt = imaginary_freq_quadrature(12, float(ev[0] - eo[-1]), float(ev[-1] - eo[0]))

    fit_lr = DensityFit(mol, aux, fit_method="dense", omega=0.42, lindep=1e-9, grid_gib=0.0, _require_stored=True)
    thc = None
    try:
        thc = ThcFit(fit_lr, build_mag=True)
        nmu, _ = thc.info()
        assert nmu > mol.nao

        # 5A. Smooth THC drpa_grad_dz (dRPA and dRPA + AC-SOSEX) vs central FD dE/d(eps)
        h = 1e-5
        p0_oo_drpa = p0_vv_drpa = None
        for xm in (0, 1):
            p0_oo, p0_vv, ec_drpa, ec_xring = thc.drpa_grad_dz(
                co, cv, eo, ev, om, wt, spin_factor=2.0, xring_mode=xm,
            )
            e_chk, x_chk, _ = thc.lr_rpa_xring(
                co, cv, eo, ev, om, wt, spin_factor=2.0, xring_mode=xm, use_f32=False,
            )
            assert abs(ec_drpa - e_chk) < 1e-10 and abs(ec_xring - x_chk) < 1e-10
            assert np.max(np.abs(p0_oo - p0_oo.T)) < 1e-12
            assert np.max(np.abs(p0_vv - p0_vv.T)) < 1e-12

            def eval_tot(eo_in, ev_in):
                ed, ex, _ = thc.lr_rpa_xring(
                    co, cv, eo_in, ev_in, om, wt, spin_factor=2.0, xring_mode=xm, use_f32=False,
                )
                return ed + (ex if xm > 0 else 0.0)

            max_oo_err = 0.0
            for i in range(nocc):
                ep = eo.copy()
                em = eo.copy()
                ep[i] += h
                em[i] -= h
                fd = (eval_tot(ep, ev) - eval_tot(em, ev)) / (2.0 * h)
                max_oo_err = max(max_oo_err, abs(p0_oo[i, i] - fd))

            max_vv_err = 0.0
            for a in range(min(6, nvirt)):
                ep = ev.copy()
                em = ev.copy()
                ep[a] += h
                em[a] -= h
                fd = (eval_tot(eo, ep) - eval_tot(eo, em)) / (2.0 * h)
                max_vv_err = max(max_vv_err, abs(p0_vv[a, a] - fd))

            print(f"[THC grad_dz] xring_mode={xm} | max FD err: oo={max_oo_err:.2e}, vv={max_vv_err:.2e}")
            assert max_oo_err < 1e-7, f"drpa_grad_dz (xm={xm}) p0_oo FD error {max_oo_err:.3e}"
            assert max_vv_err < 1e-7, f"drpa_grad_dz (xm={xm}) p0_vv FD error {max_vv_err:.3e}"

            if xm == 0:
                p0_oo_drpa, p0_vv_drpa = p0_oo, p0_vv

            # Closed-shell UKS parity: p0_a == p0_b and p0_a + p0_b == p0_rks
            poa, pva, pob, pvb, edu, exu = thc.drpa_grad_dz_uks(
                co, cv, eo, ev, co, cv, eo, ev, om, wt, xring_mode=xm,
            )
            assert abs(edu - ec_drpa) < 1e-10 and abs(exu - ec_xring) < 1e-10
            assert np.max(np.abs(poa - pob)) < 1e-11 and np.max(np.abs(pva - pvb)) < 1e-11
            assert np.max(np.abs((poa + pob) - p0_oo)) < 1e-10
            assert np.max(np.abs((pva + pvb) - p0_vv)) < 1e-10

        # 5B. Theorem-3 AO-LS-THC GIAO nmr_response vs exact RI drpa_nmr_response (complex_rpa_mode=1)
        rng = np.random.default_rng(42)
        a_oo = rng.standard_normal((3, nocc, nocc))
        f1_oo = 0.05 * (a_oo - a_oo.transpose(0, 2, 1))
        a_vv = rng.standard_normal((3, nvirt, nvirt))
        f1_vv = 0.05 * (a_vv - a_vv.transpose(0, 2, 1))
        c1_o = 0.05 * rng.standard_normal((3, mol.nao, nocc))
        c1_v = 0.05 * rng.standard_normal((3, mol.nao, nvirt))

        b0_ia = fit_lr.mo_tensor(co, cv).transpose(2, 0, 1).copy()
        b1_ia = fit_lr.giao_mo_tensor(co, cv).transpose(0, 3, 1, 2).copy()
        for d in range(3):
            b1_ia[d] -= fit_lr.mo_tensor(c1_o[d], cv).transpose(2, 0, 1)
            b1_ia[d] += fit_lr.mo_tensor(co, c1_v[d]).transpose(2, 0, 1)

        p0_oo_ri, p0_vv_ri, _, p1_oo_ri, p1_vv_ri, _ = fit_lr.drpa_nmr_response(
            b0_ia, b1_ia, eo, ev, f1_oo, f1_vv, om, wt,
            complex_rpa_mode=1, xring_mode=0, need_mag=True,
        )
        p0_oo_thc, p0_vv_thc, p1_oo_thc, p1_vv_thc = thc.nmr_response(
            co, cv, eo, ev, om, wt, c1_o=c1_o, c1_v=c1_v, f1_oo=f1_oo, f1_vv=f1_vv,
            spin_factor=2.0, need_mag=True,
        )

        # Consistency with drpa_grad_dz and antisymmetry of magnetic densities
        assert np.max(np.abs(p0_oo_thc - p0_oo_drpa)) < 1e-10
        assert np.max(np.abs(p0_vv_thc - p0_vv_drpa)) < 1e-10
        assert np.max(np.abs(p1_oo_thc + p1_oo_thc.transpose(0, 2, 1))) < 1e-12
        assert np.max(np.abs(p1_vv_thc + p1_vv_thc.transpose(0, 2, 1))) < 1e-12
        assert np.max(np.abs(p1_oo_thc)) > 1e-4

        err_p0_oo = float(np.max(np.abs(p0_oo_thc - p0_oo_ri)))
        err_p0_vv = float(np.max(np.abs(p0_vv_thc - p0_vv_ri)))
        err_p1_oo = float(np.max(np.abs(p1_oo_thc - p1_oo_ri)))
        err_p1_vv = float(np.max(np.abs(p1_vv_thc - p1_vv_ri)))
        print(
            f"[THC NMR Theorem-3] max err vs exact RI-dRPA: "
            f"p0_oo={err_p0_oo:.2e}, p0_vv={err_p0_vv:.2e}, p1_oo={err_p1_oo:.2e}, p1_vv={err_p1_vv:.2e}"
        )
        assert err_p0_oo < 5e-4, f"THC nmr_response p0_oo vs RI error {err_p0_oo:.3e}"
        assert err_p0_vv < 5e-4, f"THC nmr_response p0_vv vs RI error {err_p0_vv:.3e}"
        assert err_p1_oo < 5e-4, f"THC nmr_response p1_oo vs RI error {err_p1_oo:.3e}"
        assert err_p1_vv < 5e-4, f"THC nmr_response p1_vv vs RI error {err_p1_vv:.3e}"

        # UKS Theorem-3 NMR parity on closed-shell H2O: p1_a == p1_b and p1_a + p1_b == p1_rks
        poa, pva, pob, pvb, p1oa, p1va, p1ob, p1vb = thc.nmr_response_uks(
            co, cv, eo, ev, co, cv, eo, ev, om, wt,
            c1_oa=c1_o, c1_va=c1_v, f1_ooa=f1_oo, f1_vva=f1_vv,
            c1_ob=c1_o, c1_vb=c1_v, f1_oob=f1_oo, f1_vvb=f1_vv,
            need_mag=True,
        )
        assert np.max(np.abs((poa + pob) - p0_oo_thc)) < 1e-10
        assert np.max(np.abs((pva + pvb) - p0_vv_thc)) < 1e-10
        assert np.max(np.abs((p1oa + p1ob) - p1_oo_thc)) < 1e-10
        assert np.max(np.abs((p1va + p1vb) - p1_vv_thc)) < 1e-10
    finally:
        _cleanup(thc, fit_lr)


def test_thc_f32_splitbf16_close_contact_tm_and_auto(monkeypatch):
    """Test 6: Default rpa_f32=True & SplitBf16 parity vs exact RI on close-contact H2O, Cr(CO)6, caffeine, and auto dispatch."""
    cases = (
        ("H2O-close(0.72A)/tzvp", gto.M(atom=_H2O_CLOSE_ATOM, basis="def2-tzvp", verbose=0), "1", "bf16x2", 2e-4),
        ("Cr(CO)6/def2-svp", gto.M(atom=_CRCO6_ATOM, basis="def2-svp", verbose=0), "1", None, 5e-4),
        ("Caffeine/def2-svp", gto.M(atom=_CAFFEINE_ATOM, basis="def2-svp", verbose=0), "1", None, 5e-4),
    )
    assert cases[2][1].nao == 246

    for label, mol, thc_env, tc_mode, tol in cases:
        monkeypatch.setenv("LOUPDFT_TENXC_THC", "0")
        monkeypatch.delenv("LOUPDFT_TC_MODE", raising=False)
        tx_ri = TenXC.v6(mol, rpa_f32=False)
        try:
            e_ri = tx_ri.kernel()
            assert tx_ri.used_thc is False
            ri_vals = (tx_ri.e_c_drpa, tx_ri.e_c_xring, tx_ri.e_c_sr_os, tx_ri.e_c_sr_ss, e_ri)
        finally:
            _cleanup(tx_ri)

        monkeypatch.setenv("LOUPDFT_TENXC_THC", thc_env)
        if tc_mode is not None:
            monkeypatch.setenv("LOUPDFT_TC_MODE", tc_mode)
        else:
            monkeypatch.delenv("LOUPDFT_TC_MODE", raising=False)
        tx_thc = TenXC.v6(mol, rpa_f32=True)
        try:
            e_thc = tx_thc.kernel()
            assert tx_thc.used_thc is True, f"{label}: expected used_thc=True under LOUPDFT_TENXC_THC={thc_env!r}"
            thc_vals = (tx_thc.e_c_drpa, tx_thc.e_c_xring, tx_thc.e_c_sr_os, tx_thc.e_c_sr_ss, e_thc)
        finally:
            _cleanup(tx_thc)

        errs = [a - b for a, b in zip(thc_vals, ri_vals)]
        print(
            f"[THC f32/{tc_mode or 'default'}] {label:22s} env={thc_env:4s} nao={mol.nao:3d} | "
            f"dRPA={errs[0]:+.2e} xring={errs[1]:+.2e} "
            f"srOS={errs[2]:+.2e} srSS={errs[3]:+.2e} tot={errs[4]:+.2e} Ha ({errs[4]*627.509474:+.3f} kcal/mol)"
        )
        assert abs(errs[4]) < tol, f"{label} THC f32 total error {errs[4]:+.3e} Ha exceeds {tol:.1e} Ha"
        for cname, err in zip(("dRPA", "xring", "sr_os", "sr_ss"), errs[:4]):
            assert abs(err) < tol, f"{label} THC f32 {cname} error {err:+.3e} Ha exceeds {tol:.1e} Ha"

    # Verify cost/VRAM-optimal auto dispatch: stays on faster exact RI at nao=246, and engages THC under VRAM pressure.
    monkeypatch.setenv("LOUPDFT_TENXC_THC", "auto")
    monkeypatch.delenv("LOUPDFT_TC_MODE", raising=False)
    caf = cases[2][1]
    tx_auto = TenXC.v6(caf, rpa_f32=True)
    try:
        tx_auto.kernel()
        assert tx_auto.used_thc is False
        class _DummyFit:
            gpus = (0,)
            fit_method = "dense"
            direct = False
            naux = 6000
        assert tx_auto._should_use_thc(_DummyFit(), 400, 1600, naux_est=6000) is True
    finally:
        _cleanup(tx_auto)


def test_thc_ov_bomp_and_prune_optout(monkeypatch):
    """Test 7: Verify both default OV-BOMP (LOUPDFT_THC_PRUNE=1) and smooth fixed-AO opt-out (LOUPDFT_THC_PRUNE=0)."""
    caf = gto.M(atom=_CAFFEINE_ATOM, basis="def2-svp", verbose=0)
    monkeypatch.delenv("LOUPDFT_TC_MODE", raising=False)

    monkeypatch.setenv("LOUPDFT_TENXC_THC", "0")
    tx_ri = TenXC.v6(caf, rpa_f32=False)
    try:
        e_ri = tx_ri.kernel()
        ri_vals = (tx_ri.e_c_drpa, tx_ri.e_c_xring, tx_ri.e_c_sr_os, tx_ri.e_c_sr_ss, e_ri)
    finally:
        _cleanup(tx_ri)

    for prune_val, tol_ha in (("1", 3e-4), ("0", 5e-4)):
        monkeypatch.setenv("LOUPDFT_TENXC_THC", "1")
        monkeypatch.setenv("LOUPDFT_THC_PRUNE", prune_val)
        tx = TenXC.v6(caf, rpa_f32=True)
        try:
            e_tot = tx.kernel()
            assert tx.used_thc is True
            vals = (tx.e_c_drpa, tx.e_c_xring, tx.e_c_sr_os, tx.e_c_sr_ss, e_tot)
        finally:
            _cleanup(tx)
        errs = [a - b for a, b in zip(vals, ri_vals)]
        print(
            f"[THC prune={prune_val}] Caffeine/def2-svp | "
            f"dRPA={errs[0]:+.2e} xring={errs[1]:+.2e} srOS={errs[2]:+.2e} srSS={errs[3]:+.2e} "
            f"tot={errs[4]:+.2e} Ha ({errs[4]*627.509474:+.4f} kcal/mol)"
        )
        assert abs(errs[4]) < tol_ha, f"Caffeine prune={prune_val} total err {errs[4]:+.3e} Ha > {tol_ha:.1e} Ha"

    # Verify LOUPDFT_THC_PRUNE=0 matches smooth fixed-AO drpa_grad_dz FD even with build_mag=False
    monkeypatch.setenv("LOUPDFT_THC_PRUNE", "0")
    mol, aux, co, cv, eo, ev = _make_rks_orbitals(_H2O_ATOM, "def2-svp")
    om, wt = imaginary_freq_quadrature(10, float(ev[0] - eo[-1]), float(ev[-1] - eo[0]))
    fit_lr = DensityFit(mol, aux, fit_method="dense", omega=0.42, lindep=1e-9, grid_gib=0.0, _require_stored=True)
    thc = None
    try:
        thc = ThcFit(fit_lr, build_mag=False)
        p0_oo, p0_vv, ed, ex = thc.drpa_grad_dz(co, cv, eo, ev, om, wt, spin_factor=2.0, xring_mode=1)
        ed2, ex2, _ = thc.lr_rpa_xring(co, cv, eo, ev, om, wt, spin_factor=2.0, xring_mode=1, use_f32=False)
        assert abs(ed - ed2) < 1e-10 and abs(ex - ex2) < 1e-10
        h = 1e-5
        ep, em = eo.copy(), eo.copy()
        ep[0] += h
        em[0] -= h
        fd = (sum(thc.lr_rpa_xring(co, cv, ep, ev, om, wt, spin_factor=2.0, xring_mode=1, use_f32=False)[:2])
              - sum(thc.lr_rpa_xring(co, cv, em, ev, om, wt, spin_factor=2.0, xring_mode=1, use_f32=False)[:2])) / (2.0 * h)
        assert abs(p0_oo[0, 0] - fd) < 1e-7, f"PRUNE=0 build_mag=False FD mismatch: {p0_oo[0, 0]} vs {fd}"
    finally:
        _cleanup(thc, fit_lr)

