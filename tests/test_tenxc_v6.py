"""Tests for Molecular TenXC v6 physics and GPU kernels:
  1. Beyond-dRPA unified sr-r2SCAN correlation modes (sosex, axk, drpa_damp): exact FD V_xc,
     RKS==UKS parity, mu->0 r2SCAN recovery, 1-electron zero, and non-negative diffuse anion tail.
  2. Fast low-rank GPU AC-SOSEX / AXK and fused modes 9 & 10 (dRPA + xring + regularized MP2)
     for RKS & UKS in FP64 and FP32, exact Python reference parity, and all-order 1e cancellation.
  3. Principled RpaReg regularization (kappa, sigma^2 p=1 & p=2) exact Python einsum parity and
     strict size-consistency (H2O...H2O at 100 A).
  4. Multi-GPU response_gpus=[0, 0] parity across modes 0, 1, 2, 7, 8, 9, 10 for BOTH RKS & UKS
     (including 1-electron noccb=0 edge case).
  5. Resummed rSE(inf) gap-inversion robustness and TenXC.v6 preset smoke / TenXC.v4 freeze check.
"""
from __future__ import annotations

import numpy as np
import pytest
from pyscf import df as pyscf_df, dft, gto, scf

from loupdft.gto import DensityFit
from loupdft.tenxc import TenXC, compute_rse_closed_shell, imaginary_freq_quadrature


def _ref_mp2_reg_weight(d: np.ndarray, reg_kind: int, reg_param: float) -> np.ndarray:
    if reg_kind == 0 or reg_param <= 0.0:
        return 1.0 / d
    if reg_kind == 1:
        em = -np.expm1(-reg_param * d)
        return (em * em) / d
    if reg_kind == 2:
        em = -np.expm1(-reg_param * d * d)
        return em / d
    if reg_kind == 3:
        em = -np.expm1(-reg_param * d * d)
        return (em * em) / d
    raise ValueError(reg_kind)


def _ref_mp2_rks(b_ia: np.ndarray, eo: np.ndarray, ev: np.ndarray, reg_kind: int, reg_param: float):
    """Reference RKS OS/SS RI-MP2 from B_ia shaped (nocc, nvirt, naux)."""
    eri = np.einsum("iap,jbp->iajb", b_ia, b_ia)
    d = (ev[None, :, None, None] - eo[:, None, None, None]) + (ev[None, None, None, :] - eo[None, None, :, None])
    w = _ref_mp2_reg_weight(d, reg_kind, reg_param)
    ec_os = float(-np.sum(w * eri * eri))
    ec_ss = float(-np.sum(w * eri * (eri - eri.transpose(0, 3, 2, 1))))
    return ec_os, ec_ss


def _ref_mp2_uks(b_a: np.ndarray, eoa: np.ndarray, eva: np.ndarray,
                 b_b: np.ndarray, eob: np.ndarray, evb: np.ndarray,
                 reg_kind: int, reg_param: float):
    """Reference UKS OS/SS RI-MP2 from B_a (na, nva, naux) and B_b (nb, nvb, naux)."""
    ec_ss = 0.0
    if eoa.size >= 2 and eva.size > 0:
        _, ssa = _ref_mp2_rks(b_a, eoa, eva, reg_kind, reg_param)
        ec_ss += 0.5 * ssa
    if eob.size >= 2 and evb.size > 0:
        _, ssb = _ref_mp2_rks(b_b, eob, evb, reg_kind, reg_param)
        ec_ss += 0.5 * ssb
    ec_os = 0.0
    if eoa.size > 0 and eob.size > 0 and eva.size > 0 and evb.size > 0:
        eri_ab = np.einsum("iap,jbp->iajb", b_a, b_b)
        d_ab = (eva[None, :, None, None] - eoa[:, None, None, None]) + (
            evb[None, None, None, :] - eob[None, None, :, None]
        )
        w_ab = _ref_mp2_reg_weight(d_ab, reg_kind, reg_param)
        ec_os = float(-np.sum(w_ab * eri_ab * eri_ab))
    return ec_os, ec_ss


def _ref_xring_channel(b_ov: np.ndarray, eo: np.ndarray, ev: np.ndarray,
                       pi_list: list[np.ndarray], omegas: np.ndarray, weights: np.ndarray,
                       xring_kind: int, spin_factor: float) -> float:
    """Exact reference AC-SOSEX (kind=1) or AXK (kind=2) for one spin channel given total Pi(iw_m)."""
    nocc, nvirt, _ = b_ov.shape
    eri = np.einsum("iap,jbp->iajb", b_ov, b_ov)
    d = ev[None, :] - eo[:, None]
    total = 0.0
    for pi, om, wt in zip(pi_list, omegas, weights):
        q, u = np.linalg.eigh(0.5 * (pi + pi.T))
        q = np.maximum(q, 0.0)
        if xring_kind == 1:
            mq = np.where(q < 1e-5, 0.5 - q / 3.0 + 0.25 * q * q, (q - np.log1p(q)) / np.where(q > 0, q * q, 1.0))
        else:
            mq = np.where(
                q < 1e-5,
                0.5 - 2.0 * q / 3.0 + 0.75 * q * q,
                (np.log1p(q) - q / (1.0 + q)) / np.where(q > 0, q * q, 1.0),
            )
        m_mat = (u * mq) @ u.T
        f = (2.0 * d) / (d * d + om * om)
        # W_{ia,jb} = sum_{P,Q} B_{ia,P} M_{PQ} B_{jb,Q}
        bm = np.einsum("iap,pq->iaq", b_ov, m_mat)
        w_mat = np.einsum("iaq,jbq->iajb", bm, b_ov)
        # sum_{i,j,a,b} f_ia f_jb (ib|ja) W_{ia,jb}
        val = float(np.einsum("ia,jb,ibja,iajb->", f, f, eri, w_mat))
        total += spin_factor * (wt / (2.0 * np.pi)) * val
    return total


def _make_rks_setup(atom: str, basis: str = "def2-svp", omega: float = 0.42):
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    aux = pyscf_df.addons.make_auxmol(mol, "def2-universal-jkfit")
    mf = scf.RHF(mol).density_fit().run()
    nocc = mol.nelectron // 2
    co = mf.mo_coeff[:, :nocc]
    cv = mf.mo_coeff[:, nocc:]
    eo = mf.mo_energy[:nocc]
    ev = mf.mo_energy[nocc:]
    fit = DensityFit(mol, aux, fit_method="dense", omega=omega, lindep=1e-9, grid_gib=0.0, _require_stored=True)
    return mol, fit, co, cv, eo, ev


def _make_uks_setup(atom: str, spin: int, basis: str = "def2-svp", omega: float = 0.42):
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
    aux = pyscf_df.addons.make_auxmol(mol, "def2-universal-jkfit")
    mf = scf.UHF(mol).density_fit().run()
    na, nb = mol.nelec
    ca, cb = mf.mo_coeff
    ea, eb = mf.mo_energy
    coa, cva, eoa, eva = ca[:, :na], ca[:, na:], ea[:na], ea[na:]
    cob, cvb, eob, evb = cb[:, :nb], cb[:, nb:], eb[:nb], eb[nb:]
    fit = DensityFit(mol, aux, fit_method="dense", omega=omega, lindep=1e-9, grid_gib=0.0, _require_stored=True)
    return mol, fit, coa, cva, eoa, eva, cob, cvb, eob, evb


def test_v6_sr_corr_fd_rks_uks_and_nonneg_tail():
    """Verify exact FD V_xc, RKS==UKS parity, mu->0 recovery, 1e zero, and non-negative diffuse tail."""
    rng = np.random.default_rng(2026)
    v6_kinds = ("sr_r2scan_ityh_sosex", "sr_r2scan_ityh_axk", "sr_r2scan_ityh_drpa_damp")

    # 1. Closed-shell H2O: FD potential, RKS == UKS parity, mu=0 exact r2SCAN recovery
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0)
    aux = pyscf_df.addons.make_auxmol(mol, "def2-universal-jkfit")
    grids = dft.gen_grid.Grids(mol)
    grids.level = 2
    grids.build()
    dm = scf.RHF(mol).density_fit().run().make_rdm1()
    d = rng.standard_normal(dm.shape)
    d = 0.5 * (d + d.T)
    d /= np.linalg.norm(d)
    eps = 1e-5

    fit = DensityFit(mol, aux, fit_method="dense", omega=0.0)
    fit.set_grid(grids.coords, grids.weights)
    e_r20, _, v_r20 = fit.vxc(dm, "r2scan", 1.0, 1.0, omega=0.0)
    for kind in v6_kinds:
        e0, _, v0 = fit.vxc(dm, kind, 0.5, 0.5, omega=0.42)
        ep, _, _ = fit.vxc(dm + eps * d, kind, 0.5, 0.5, omega=0.42)
        em, _, _ = fit.vxc(dm - eps * d, kind, 0.5, 0.5, omega=0.42)
        fd = (ep - em) / (2.0 * eps)
        an = float(np.einsum("ij,ji->", v0, d))
        assert abs(fd - an) < 1e-8, f"{kind} RKS FD mismatch: {fd} vs {an}"

        eu, _, va, vb = fit.vxc_uks_rs(0.5 * dm, 0.5 * dm, kind, 0.5, 0.5, omega=0.42)
        assert abs(e0 - eu) < 1e-12, f"{kind} RKS/UKS energy mismatch: {e0} vs {eu}"
        assert np.max(np.abs(v0 - va)) < 1e-11 and np.max(np.abs(v0 - vb)) < 1e-11

        ez, _, vz = fit.vxc(dm, kind, 1.0, 1.0, omega=0.0)
        assert abs(ez - e_r20) < 1e-12 and np.max(np.abs(vz - v_r20)) < 1e-11

    # 2. Open-shell O2 triplet: exact UKS analytical V_xc vs central FD
    o2 = gto.M(atom="O 0 0 0; O 0 0 1.21", basis="def2-svp", spin=2, verbose=0)
    aux_o2 = pyscf_df.addons.make_auxmol(o2, "def2-universal-jkfit")
    grids_o2 = dft.gen_grid.Grids(o2)
    grids_o2.level = 2
    grids_o2.build()
    dma, dmb = scf.UHF(o2).density_fit().run().make_rdm1()
    da = rng.standard_normal(dma.shape)
    da = 0.5 * (da + da.T)
    da /= np.linalg.norm(da)
    db = rng.standard_normal(dmb.shape)
    db = 0.5 * (db + db.T)
    db /= np.linalg.norm(db)
    eps_u = 1e-4
    fit_o2 = DensityFit(o2, aux_o2, fit_method="dense", omega=0.0)
    fit_o2.set_grid(grids_o2.coords, grids_o2.weights)
    for kind in v6_kinds:
        _, _, va, vb = fit_o2.vxc_uks_rs(dma, dmb, kind, 0.5, 0.5, omega=0.42)
        ep, _, _, _ = fit_o2.vxc_uks_rs(dma + eps_u * da, dmb + eps_u * db, kind, 0.5, 0.5, omega=0.42)
        em, _, _, _ = fit_o2.vxc_uks_rs(dma - eps_u * da, dmb - eps_u * db, kind, 0.5, 0.5, omega=0.42)
        fd = (ep - em) / (2.0 * eps_u)
        an = float(np.einsum("ij,ji->", va, da) + np.einsum("ij,ji->", vb, db))
        assert abs(fd - an) < 1e-8, f"{kind} UKS FD mismatch: {fd} vs {an}"

    # 3. 1-electron H atom: pure correlation energy must vanish identically
    h = gto.M(atom="H 0 0 0", basis="def2-svp", spin=1, verbose=0)
    aux_h = pyscf_df.addons.make_auxmol(h, "def2-universal-jkfit")
    grids_h = dft.gen_grid.Grids(h)
    grids_h.level = 2
    grids_h.build()
    dm_ha, dm_hb = scf.UHF(h).density_fit().run().make_rdm1()
    fit_h = DensityFit(h, aux_h, fit_method="dense", omega=0.0)
    fit_h.set_grid(grids_h.coords, grids_h.weights)
    for kind in v6_kinds:
        ec_1e, _, _, _ = fit_h.vxc_uks_rs(dm_ha, dm_hb, kind, 0.0, 1.0, omega=0.42)
        assert abs(ec_1e) < 1e-12, f"{kind} 1-electron correlation non-zero: {ec_1e}"

    # 4. Diffuse anion F- (def2-svpd): all v6 sr_corr modes stay strictly <= 0 and avoid legacy tail repulsion
    fm = gto.M(atom="F 0 0 0", basis="def2-svpd", charge=-1, verbose=0)
    aux_fm = pyscf_df.addons.make_auxmol(fm, "def2-universal-jkfit")
    grids_fm = dft.gen_grid.Grids(fm)
    grids_fm.level = 2
    grids_fm.build()
    dm_fm = scf.RHF(fm).density_fit().run().make_rdm1()
    fit_fm = DensityFit(fm, aux_fm, fit_method="dense", omega=0.0)
    fit_fm.set_grid(grids_fm.coords, grids_fm.weights)
    ec_drpa_legacy, _, _ = fit_fm.vxc(dm_fm, "sr_r2scan_ityh_drpa", 0.0, 1.0, omega=0.42)
    ec_drpa_damp, _, _ = fit_fm.vxc(dm_fm, "sr_r2scan_ityh_drpa_damp", 0.0, 1.0, omega=0.42)
    ec_sosex, _, _ = fit_fm.vxc(dm_fm, "sr_r2scan_ityh_sosex", 0.0, 1.0, omega=0.42)
    ec_axk, _, _ = fit_fm.vxc(dm_fm, "sr_r2scan_ityh_axk", 0.0, 1.0, omega=0.42)
    for name, val in (("drpa_damp", ec_drpa_damp), ("sosex", ec_sosex), ("axk", ec_axk)):
        assert val < 0.0, f"{name} gave non-negative F- correlation: {val}"
    assert ec_drpa_damp < ec_drpa_legacy, "drpa_damp should remove positive diffuse-tail artifact on F-"


def test_v6_fused_xring_modes_9_10_rks_uks_and_1e():
    """Verify fast low-rank modes 1/2 and fused modes 9/10 vs Python einsum, FP32, UKS, and 1e exactness."""
    # 1. Closed-shell H2O vs exact Python reference
    _, fit, co, cv, eo, ev = _make_rks_setup("O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587")
    dmin, dmax = float(ev[0] - eo[-1]), float(ev[-1] - eo[0])
    om, wt = imaginary_freq_quadrature(12, dmin, dmax)
    b_ia = fit.mo_tensor(co, cv)
    d = ev[None, :] - eo[:, None]
    pi_list = []
    for w in om:
        fac = np.sqrt(2.0 * 2.0 * d / (d * d + w * w))
        bw = (b_ia * fac[:, :, None]).reshape(-1, b_ia.shape[2])
        pi_list.append(bw.T @ bw)

    ref_sosex = _ref_xring_channel(b_ia, eo, ev, pi_list, om, wt, 1, 2.0)
    ref_axk = _ref_xring_channel(b_ia, eo, ev, pi_list, om, wt, 2, 2.0)

    e_drpa0, _, _ = fit.ri_drpa(co, cv, eo, ev, om, wt, spin_factor=2.0, xring_mode=0)
    e_drpa1, e_sosex1, _ = fit.ri_drpa(co, cv, eo, ev, om, wt, spin_factor=2.0, xring_mode=1)
    e_drpa2, e_axk2, _ = fit.ri_drpa(co, cv, eo, ev, om, wt, spin_factor=2.0, xring_mode=2)
    assert abs(e_drpa1 - e_drpa0) < 1e-11 and abs(e_drpa2 - e_drpa0) < 1e-11
    assert abs(e_sosex1 - ref_sosex) < 1e-9, f"RKS AC-SOSEX mismatch: {e_sosex1} vs {ref_sosex}"
    assert abs(e_axk2 - ref_axk) < 1e-9, f"RKS AXK mismatch: {e_axk2} vs {ref_axk}"

    # Fused modes 9 (SOSEX+MP2) and 10 (AXK+MP2) across all RpaReg kernels
    for reg_kind, reg_param in ((0, 0.0), (1, 1.45), (2, 3.0), (3, 3.0)):
        os7, ss7, t7 = fit.ri_drpa(
            co, cv, eo, ev, np.array([0.0]), np.array([1.0]),
            spin_factor=2.0, xring_mode=7, reg_kind=reg_kind, reg_param=reg_param,
        )
        assert abs(t7["ec_os_mp2"] - os7) < 1e-12 and abs(t7["ec_ss_mp2"] - ss7) < 1e-12
        for mode, ref_x in ((9, e_sosex1), (10, e_axk2)):
            dr, xr, td = fit.ri_drpa(
                co, cv, eo, ev, om, wt, spin_factor=2.0, xring_mode=mode,
                reg_kind=reg_kind, reg_param=reg_param,
            )
            assert abs(dr - e_drpa0) < 1e-11
            assert abs(xr - ref_x) < 1e-11
            assert abs(td["ec_os_mp2"] - os7) < 1e-11
            assert abs(td["ec_ss_mp2"] - ss7) < 1e-11

    # FP32 parity for fused modes 9 & 10 (< 1e-4 Ha vs FP64)
    for mode, ref_x in ((9, e_sosex1), (10, e_axk2)):
        dr32, xr32, td32 = fit.ri_drpa(
            co, cv, eo, ev, om, wt, spin_factor=2.0, xring_mode=mode,
            ozaki_slices=-1, reg_kind=2, reg_param=3.0,
        )
        os_ref, ss_ref, _ = fit.ri_drpa(
            co, cv, eo, ev, np.array([0.0]), np.array([1.0]),
            spin_factor=2.0, xring_mode=7, reg_kind=2, reg_param=3.0,
        )
        assert abs(dr32 - e_drpa0) < 1e-4
        assert abs(xr32 - ref_x) < 1e-4
        assert abs(td32["ec_os_mp2"] - os_ref) < 1e-4
        assert abs(td32["ec_ss_mp2"] - ss_ref) < 1e-4

    # Closed-shell UKS == RKS exact parity on mode 9
    dr_u, xr_u, td_u = fit.ri_drpa_uks(
        co, cv, eo, ev, co, cv, eo, ev, om, wt, xring_mode=9, reg_kind=2, reg_param=3.0,
    )
    dr_r, xr_r, td_r = fit.ri_drpa(
        co, cv, eo, ev, om, wt, spin_factor=2.0, xring_mode=9, reg_kind=2, reg_param=3.0,
    )
    assert abs(dr_u - dr_r) < 1e-11 and abs(xr_u - xr_r) < 1e-11
    assert abs(td_u["ec_os_mp2"] - td_r["ec_os_mp2"]) < 1e-11
    assert abs(td_u["ec_ss_mp2"] - td_r["ec_ss_mp2"]) < 1e-11

    # 2. Open-shell OH doublet UKS vs exact Python reference + fused mode 9/10 + FP32
    _, fit_oh, coa, cva, eoa, eva, cob, cvb, eob, evb = _make_uks_setup("O 0 0 0; H 0 0 0.97", spin=1)
    dmin_u = min(float(eva[0] - eoa[-1]), float(evb[0] - eob[-1]))
    dmax_u = max(float(eva[-1] - eoa[0]), float(evb[-1] - eob[0]))
    om_u, wt_u = imaginary_freq_quadrature(12, dmin_u, dmax_u)
    ba = fit_oh.mo_tensor(coa, cva)
    bb = fit_oh.mo_tensor(cob, cvb)
    da_g, db_g = eva[None, :] - eoa[:, None], evb[None, :] - eob[:, None]
    pi_u = []
    for w in om_u:
        wa = (ba * np.sqrt(2.0 * da_g / (da_g * da_g + w * w))[:, :, None]).reshape(-1, ba.shape[2])
        wb = (bb * np.sqrt(2.0 * db_g / (db_g * db_g + w * w))[:, :, None]).reshape(-1, bb.shape[2])
        pi_u.append(wa.T @ wa + wb.T @ wb)
    ref_u_sosex = (
        _ref_xring_channel(ba, eoa, eva, pi_u, om_u, wt_u, 1, 1.0)
        + _ref_xring_channel(bb, eob, evb, pi_u, om_u, wt_u, 1, 1.0)
    )
    ref_u_axk = (
        _ref_xring_channel(ba, eoa, eva, pi_u, om_u, wt_u, 2, 1.0)
        + _ref_xring_channel(bb, eob, evb, pi_u, om_u, wt_u, 2, 1.0)
    )
    ref_u_os, ref_u_ss = _ref_mp2_uks(ba, eoa, eva, bb, eob, evb, 2, 3.0)
    dr9, xr9, t9 = fit_oh.ri_drpa_uks(
        coa, cva, eoa, eva, cob, cvb, eob, evb, om_u, wt_u, xring_mode=9, reg_kind=2, reg_param=3.0,
    )
    dr10, xr10, t10 = fit_oh.ri_drpa_uks(
        coa, cva, eoa, eva, cob, cvb, eob, evb, om_u, wt_u, xring_mode=10, reg_kind=2, reg_param=3.0,
    )
    assert abs(dr9 - dr10) < 1e-11
    assert abs(xr9 - ref_u_sosex) < 1e-9, f"UKS AC-SOSEX mismatch: {xr9} vs {ref_u_sosex}"
    assert abs(xr10 - ref_u_axk) < 1e-9, f"UKS AXK mismatch: {xr10} vs {ref_u_axk}"
    assert abs(t9["ec_os_mp2"] - ref_u_os) < 1e-11 and abs(t9["ec_ss_mp2"] - ref_u_ss) < 1e-11
    assert abs(t10["ec_os_mp2"] - ref_u_os) < 1e-11 and abs(t10["ec_ss_mp2"] - ref_u_ss) < 1e-11
    dr9_f32, xr9_f32, t9_f32 = fit_oh.ri_drpa_uks(
        coa, cva, eoa, eva, cob, cvb, eob, evb, om_u, wt_u,
        xring_mode=9, ozaki_slices=-1, reg_kind=2, reg_param=3.0,
    )
    assert abs(dr9_f32 - dr9) < 1e-4 and abs(xr9_f32 - xr9) < 1e-4
    assert abs(t9_f32["ec_os_mp2"] - ref_u_os) < 1e-4 and abs(t9_f32["ec_ss_mp2"] - ref_u_ss) < 1e-4

    # 3. 1-electron H atom: exact all-order dRPA + AC-SOSEX == 0 cancellation (< 1e-12 Ha)
    _, fit_h, coa_h, cva_h, eoa_h, eva_h, cob_h, cvb_h, eob_h, evb_h = _make_uks_setup("H 0 0 0", spin=1, basis="def2-tzvp")
    om_h, wt_h = imaginary_freq_quadrature(16, float(eva_h[0] - eoa_h[-1]), float(eva_h[-1] - eoa_h[0]))
    dr_h1, xr_h1, _ = fit_h.ri_drpa(coa_h, cva_h, eoa_h, eva_h, om_h, wt_h, spin_factor=1.0, xring_mode=1)
    assert abs(dr_h1) > 1e-5 and abs(dr_h1 + xr_h1) < 1e-12, f"1e RKS-s1 cancellation failed: {dr_h1} + {xr_h1}"
    for mode in (1, 9):
        dr_hu, xr_hu, td_hu = fit_h.ri_drpa_uks(
            coa_h, cva_h, eoa_h, eva_h, cob_h, cvb_h, eob_h, evb_h, om_h, wt_h, xring_mode=mode,
        )
        assert abs(dr_hu + xr_hu) < 1e-12, f"1e UKS mode {mode} cancellation failed: {dr_hu} + {xr_hu}"
        assert abs(td_hu["ec_os_mp2"]) < 1e-14 and abs(td_hu["ec_ss_mp2"]) < 1e-14


def test_v6_rpareg_sigma2_and_size_consistency():
    """Verify exact RpaReg (kappa, sigma2 p=1 & p=2) vs Python einsum, smooth limits, and size-consistency."""
    _, fit, co, cv, eo, ev = _make_rks_setup("O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587")
    b_ia = fit.mo_tensor(co, cv)
    u0, w1 = np.array([0.0]), np.array([1.0])

    # Exact einsum parity for all RpaReg modes
    for reg_kind, reg_param in ((0, 0.0), (1, 1.45), (2, 3.0), (3, 3.0)):
        ref_os, ref_ss = _ref_mp2_rks(b_ia, eo, ev, reg_kind, reg_param)
        os_g, ss_g, td = fit.ri_drpa(
            co, cv, eo, ev, u0, w1, spin_factor=2.0, xring_mode=7, reg_kind=reg_kind, reg_param=reg_param,
        )
        assert abs(os_g - ref_os) < 1e-11 and abs(ss_g - ref_ss) < 1e-11
        assert abs(td["ec_ss_mp2"] - ref_ss) < 1e-11

    # Smooth asymptotic limits of sigma2 (p=1): large sigma -> unregularized; tiny sigma -> 0
    os_unreg, ss_unreg, _ = fit.ri_drpa(co, cv, eo, ev, u0, w1, spin_factor=2.0, xring_mode=7)
    os_inf, ss_inf, _ = fit.ri_drpa(
        co, cv, eo, ev, u0, w1, spin_factor=2.0, xring_mode=7, reg_kind=2, reg_param=1e6,
    )
    os_tiny, ss_tiny, _ = fit.ri_drpa(
        co, cv, eo, ev, u0, w1, spin_factor=2.0, xring_mode=7, reg_kind=2, reg_param=1e-8,
    )
    assert abs(os_inf - os_unreg) < 1e-11 and abs(ss_inf - ss_unreg) < 1e-11
    assert abs(os_tiny) < 1e-6 and abs(ss_tiny) < 1e-6

    # Strict size-consistency at 100 A for full TenXC.v6 (sigma2=3.0 + AC-SOSEX + sr_corr="sosex" + rSE(inf)).
    # Use nonpolar spherical Ne atoms (4 active valence orbitals, zero multipoles; avoids classical -2 mu^2 / R^3
    # ~ -1.6e-7 Ha dipole-dipole attraction of collinear polar H2O at 100 A).
    mol1 = gto.M(atom="Ne 0 0 0", basis="def2-svp", verbose=0)
    mol2 = gto.M(atom="Ne 0 0 0; Ne 0 0 100.0", basis="def2-svp", verbose=0)
    kw = dict(auxbasis_corr=None, rpa_f32=False, lr_compress=0.0,
              coarse_grid_level=None, single_switch=None, conv_tol=1e-12)
    e1 = TenXC.v6(mol1, **kw).kernel()
    e2 = TenXC.v6(mol2, **kw).kernel()
    assert abs(e2 - 2.0 * e1) < 1e-8, f"TenXC.v6 size-consistency error: {e2 - 2.0 * e1:.3e} Ha"


def test_v6_multigpu_response_gpus_rks_and_uks():
    """Verify multi-GPU response_gpus=[0, 0] parity (< 1e-11 Ha) across ALL modes 0,1,2,7,8,9,10 for RKS & UKS."""
    # 1. RKS H2O across modes 0, 1, 2, 7, 8, 9, 10
    _, fit, co, cv, eo, ev = _make_rks_setup("O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587")
    om, wt = imaginary_freq_quadrature(12, float(ev[0] - eo[-1]), float(ev[-1] - eo[0]))
    om8, wt8 = np.append(om, 0.0), np.append(wt, 0.0)
    u0, w1 = np.array([0.0]), np.array([1.0])

    for mode, nodes, weights, rk, rp in (
        (0, om, wt, 0, 0.0),
        (1, om, wt, 0, 0.0),
        (2, om, wt, 0, 0.0),
        (7, u0, w1, 2, 3.0),
        (8, om8, wt8, 2, 3.0),
        (9, om, wt, 2, 3.0),
        (10, om, wt, 2, 3.0),
    ):
        e1, x1, t1 = fit.ri_drpa(
            co, cv, eo, ev, nodes, weights, spin_factor=2.0, xring_mode=mode, reg_kind=rk, reg_param=rp,
        )
        e2, x2, t2 = fit.ri_drpa(
            co, cv, eo, ev, nodes, weights, spin_factor=2.0, xring_mode=mode,
            reg_kind=rk, reg_param=rp, response_gpus=[0, 0],
        )
        assert abs(e1 - e2) < 1e-11, f"RKS mode {mode} ec_drpa 2-rank mismatch: {e1} vs {e2}"
        assert abs(x1 - x2) < 1e-11, f"RKS mode {mode} ec_xring 2-rank mismatch: {x1} vs {x2}"
        assert abs(t1["ec_os_mp2"] - t2["ec_os_mp2"]) < 1e-11
        assert abs(t1["ec_ss_mp2"] - t2["ec_ss_mp2"]) < 1e-11
        assert t2["response_layout"]["backend"] == "shared" and len(t2["response_layout"]["ranks"]) == 2

    # FP32 2-rank parity on mode 9
    e1_32, x1_32, t1_32 = fit.ri_drpa(
        co, cv, eo, ev, om, wt, spin_factor=2.0, xring_mode=9, ozaki_slices=-1, reg_kind=2, reg_param=3.0,
    )
    e2_32, x2_32, t2_32 = fit.ri_drpa(
        co, cv, eo, ev, om, wt, spin_factor=2.0, xring_mode=9, ozaki_slices=-1,
        reg_kind=2, reg_param=3.0, response_gpus=[0, 0],
    )
    assert abs(e1_32 - e2_32) < 1e-6 and abs(x1_32 - x2_32) < 1e-6
    assert abs(t1_32["ec_os_mp2"] - t2_32["ec_os_mp2"]) < 1e-6
    assert abs(t1_32["ec_ss_mp2"] - t2_32["ec_ss_mp2"]) < 1e-6

    # 2. UKS OH doublet across modes 0, 1, 2, 7, 8, 9, 10
    _, fit_oh, coa, cva, eoa, eva, cob, cvb, eob, evb = _make_uks_setup("O 0 0 0; H 0 0 0.97", spin=1)
    dmin_u = min(float(eva[0] - eoa[-1]), float(evb[0] - eob[-1]))
    dmax_u = max(float(eva[-1] - eoa[0]), float(evb[-1] - eob[0]))
    om_u, wt_u = imaginary_freq_quadrature(12, dmin_u, dmax_u)
    om8_u, wt8_u = np.append(om_u, 0.0), np.append(wt_u, 0.0)
    for mode, nodes, weights, rk, rp in (
        (0, om_u, wt_u, 0, 0.0),
        (1, om_u, wt_u, 0, 0.0),
        (2, om_u, wt_u, 0, 0.0),
        (7, u0, w1, 2, 3.0),
        (8, om8_u, wt8_u, 2, 3.0),
        (9, om_u, wt_u, 2, 3.0),
        (10, om_u, wt_u, 2, 3.0),
    ):
        e1, x1, t1 = fit_oh.ri_drpa_uks(
            coa, cva, eoa, eva, cob, cvb, eob, evb, nodes, weights,
            xring_mode=mode, reg_kind=rk, reg_param=rp,
        )
        e2, x2, t2 = fit_oh.ri_drpa_uks(
            coa, cva, eoa, eva, cob, cvb, eob, evb, nodes, weights,
            xring_mode=mode, reg_kind=rk, reg_param=rp, response_gpus=[0, 0],
        )
        assert abs(e1 - e2) < 1e-11, f"UKS mode {mode} ec_drpa 2-rank mismatch: {e1} vs {e2}"
        assert abs(x1 - x2) < 1e-11, f"UKS mode {mode} ec_xring 2-rank mismatch: {x1} vs {x2}"
        assert abs(t1["ec_os_mp2"] - t2["ec_os_mp2"]) < 1e-11
        assert abs(t1["ec_ss_mp2"] - t2["ec_ss_mp2"]) < 1e-11
        assert t2["response_layout"]["backend"] == "shared" and len(t2["response_layout"]["ranks"]) == 2

    # 3. 1-electron UKS H atom (noccb == 0) under response_gpus=[0, 0]
    _, fit_h, coa_h, cva_h, eoa_h, eva_h, cob_h, cvb_h, eob_h, evb_h = _make_uks_setup("H 0 0 0", spin=1)
    om_h, wt_h = imaginary_freq_quadrature(12, float(eva_h[0] - eoa_h[-1]), float(eva_h[-1] - eoa_h[0]))
    for mode in (7, 9):
        nodes, weights = (u0, w1) if mode == 7 else (om_h, wt_h)
        e1, x1, _ = fit_h.ri_drpa_uks(
            coa_h, cva_h, eoa_h, eva_h, cob_h, cvb_h, eob_h, evb_h, nodes, weights, xring_mode=mode,
        )
        e2, x2, _ = fit_h.ri_drpa_uks(
            coa_h, cva_h, eoa_h, eva_h, cob_h, cvb_h, eob_h, evb_h, nodes, weights,
            xring_mode=mode, response_gpus=[0, 0],
        )
        assert abs(e1 - e2) < 1e-11 and abs(x1 - x2) < 1e-11


def test_v6_rse_resum_and_preset_smoke():
    """Verify gap-inversion-safe rSE(inf), TenXC.v6 end-to-end RKS/UKS/1e/multi-GPU, and TenXC.v4 freeze."""
    # 1. rSE(inf) stays finite and exact on an inverted target gap; rse_mode='pt2' still raises
    c = np.eye(2)
    f_inv = np.array([[0.1, 0.25], [0.25, -0.1]])  # f_vv < f_oo (inverted gap)
    with pytest.raises(ValueError, match="positive semicanonical target gap"):
        compute_rse_closed_shell(f_inv, c, 1, rse_mode="pt2")
    e_pt2, e_res = compute_rse_closed_shell(f_inv, c, 1, rse_mode="resum")
    assert np.isnan(e_pt2)
    eig0 = np.linalg.eigvalsh(f_inv)[0]
    assert abs(e_res - 2.0 * (eig0 - 0.1)) < 1e-13

    # 2. TenXC.v6 end-to-end: H2O (1-GPU vs response_gpus=[0, 0]), OH UKS, and H 1-electron exactness
    h2o = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0)
    tx1 = TenXC.v6(h2o, rpa_f32=False)
    e1 = tx1.kernel()
    tx2 = TenXC.v6(h2o, rpa_f32=False, response_gpus=[0, 0])
    e2 = tx2.kernel()
    assert tx1.sr_corr == "sosex" and tx1.xring == "sosex" and tx1.rse_mode == "resum"
    assert tx1.sigma2 == pytest.approx(4.0) and tx1._reg_kind == 2
    assert tx1.e_c_xring > 1e-4
    assert abs(e1 - e2) < 1e-10, f"TenXC.v6 response_gpus=[0,0] mismatch: {e1} vs {e2}"
    assert "rpa" in tx2.response_layout

    oh = gto.M(atom="O 0 0 0; H 0 0 0.97", basis="def2-svp", spin=1, verbose=0)
    tx_oh1 = TenXC.v6(oh, rpa_f32=False)
    e_oh1 = tx_oh1.kernel()
    tx_oh2 = TenXC.v6(oh, rpa_f32=False, response_gpus=[0, 0])
    e_oh2 = tx_oh2.kernel()
    assert abs(e_oh1 - e_oh2) < 1e-10
    assert tx_oh1.e_c_xring > 1e-4

    h_atom = gto.M(atom="H 0 0 0", basis="def2-tzvp", spin=1, verbose=0)
    tx_h = TenXC.v6(h_atom, rpa_f32=False)
    e_h = tx_h.kernel()
    assert abs(tx_h.e_c_drpa + tx_h.e_c_xring) < 1e-11
    assert abs(e_h - (-0.49981)) * 627.509474 < 0.8

    # 3. TenXC.v4 defaults frozen intact + lr_compress kwarg exposed
    tx_v4 = TenXC.v4(h2o)
    assert tx_v4.sr_corr == "drpa" and tx_v4.xring == "none" and tx_v4.rse_mode == "pt2"
    assert tx_v4.kappa == 0.0 and tx_v4.sigma2 == 0.0 and tx_v4.lr_compress == pytest.approx(1e-6)
    tx_v4_unc = TenXC.v4(h2o, lr_compress=0.0)
    assert tx_v4_unc.lr_compress == 0.0
