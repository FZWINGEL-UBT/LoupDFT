"""Verification suite for TenXC v8 molecular physics extensions:
  1) Strictly-concave cross-spin Log-RPA opposite-spin mid-range correlation:
       g_log(sigma; beta) = (2 / beta^2) * [ln(1 + beta * sigma) - beta * sigma],
       E_MR^{Log-RPA}(omega_lo, omega_hi; beta) = E_c^{Log-OS}(omega_hi; beta) - E_c^{Log-OS}(omega_lo; beta),
     with universal beta-scaled 3D-UEG short-range complement in xc_sr_v7.hpp
     (Perdew & Wang, PRB 45, 13244 (1992); Wang & Perdew, PRB 43, 8911 (1991);
     Toulouse, Colonna & Savin, PRA 70, 062505 (2004)).
  2) 1A-i (`unpaired_sosex="vh_res_w2"`): strictly O(N^3) symmetric virtual-hole unpaired-spin
     LR-AC-SOSEX using the residual Iso-PGG interaction K_res = V_LR + F_x^{Iso-PGG}
     (exact 0 on RKS, closed-shell UKS, 1-e, and 1-orbital channels such as He2+;
     Gruneis et al., JCP 131, 154115 (2009); Petersilka, Gossmann & Gross, PRL 76, 1212 (1996)).
  3) Exact mr_beta > 0 validation lock, analytical XC derivatives (RKS & UKS),
     RI in-core == RI tiled == THC parity, 100 A size-consistency across all 5 dimer classes
     (incl. high-spin ferromagnetic identical-radical dimers),
     analytic correlated nuclear gradients (RI & THC), and GIAO NMR gauge-origin invariance.
"""

from __future__ import annotations

import math
import os

import numpy as np
import pytest
from pyscf import df, gto, scf

from loupdft._lib import release_cached_devices
from loupdft.tenxc import imaginary_freq_quadrature
from loupdft.tenxc_v7 import (
    TenXCV7,
    _vxc_v7_rks,
    _vxc_v7_uks,
)


def _exact_log_rpa_ref(
    mol,
    coa,
    cva,
    eoa,
    eva,
    cob,
    cvb,
    eob,
    evb,
    omega_lo: float,
    omega_hi: float,
    beta: float,
    omegas: np.ndarray,
    weights: np.ndarray,
):
    """Independent FP64 NumPy reference for cross-spin Log-RPA OS-MR on the J-metric auxiliary basis."""
    auxmol = df.make_auxmol(mol, auxbasis=df.make_auxbasis(mol, mp2fit=True))
    j2c = auxmol.intor("int2c2e")
    ej, uj = np.linalg.eigh(0.5 * (j2c + j2c.T))
    cut = 1e-12 * float(ej.max())
    jih = (uj * np.where(ej > cut, 1.0 / np.sqrt(np.maximum(ej, cut)), 0.0)[None, :]) @ uj.T

    def v_aux(om):
        with auxmol.with_range_coulomb(float(om)):
            v2c = auxmol.intor("int2c2e")
        m = jih @ v2c @ jih
        return 0.5 * (m + m.T)

    v_lo, v_hi = v_aux(omega_lo), v_aux(omega_hi)
    int3c = df.incore.aux_e2(mol, auxmol, intor="int3c2e")
    ba = np.einsum("uvP,ui,va->iaP", int3c, coa, cva, optimize=True).reshape(coa.shape[1] * cva.shape[1], auxmol.nao) @ jih
    bb = np.einsum("uvP,ui,va->iaP", int3c, cob, cvb, optimize=True).reshape(cob.shape[1] * cvb.shape[1], auxmol.nao) @ jih
    da = (eva[None, :] - eoa[:, None]).ravel()
    db = (evb[None, :] - eob[:, None]).ravel()

    def log_os_at(vmat):
        ev_v, uv = np.linalg.eigh(vmat)
        lv = uv * np.sqrt(np.maximum(ev_v, 0.0))[None, :]
        acc = 0.0
        inv_b2 = 2.0 / (beta * beta)
        for wv, ww in zip(omegas, weights):
            pia = (ba * (2.0 * da / (da * da + wv * wv))[:, None]).T @ ba
            pib = (bb * (2.0 * db / (db * db + wv * wv))[:, None]).T @ bb
            ma = 0.5 * (lv.T @ pia @ lv + (lv.T @ pia @ lv).T)
            mb = 0.5 * (lv.T @ pib @ lv + (lv.T @ pib @ lv).T)
            ea, ua = np.linalg.eigh(ma)
            ea = np.maximum(ea, 0.0)
            ma_half = (ua * np.sqrt(ea)[None, :]) @ ua.T
            prod = ma_half @ mb @ ma_half
            prod = 0.5 * (prod + prod.T)
            sig = np.sqrt(np.maximum(np.linalg.eigvalsh(prod), 0.0))
            bx = beta * sig
            g = np.where(bx > 1e-4, inv_b2 * (np.log1p(bx) - bx), -(sig * sig) * (1.0 - (2.0 / 3.0) * bx + 0.5 * bx * bx))
            acc += (ww / (2.0 * math.pi)) * float(np.sum(g))
        return acc

    e_hi = log_os_at(v_hi)
    e_lo = log_os_at(v_lo)
    return e_hi, e_lo, e_hi - e_lo


def test_v8_presets_and_mr_beta_validation():
    """Verify mr_beta > 0 validation lock, unpaired_sosex modes, and untouched v7.x presets."""
    mol = gto.M(atom="H 0 0 0; F 0 0 0.917", basis="def2-svp", verbose=0)

    # Named v7.1 / v7.2 presets remain untouched
    c1 = TenXCV7.v7_1(mol)
    assert (c1.mr_mode, c1.sigma2, c1.unpaired_sosex) == ("diff", 4.0, "none")
    c2tm = TenXCV7.v7_2_tm(mol)
    assert (c2tm.mr_mode, c2tm.sigma2, c2tm.unpaired_sosex) == ("ring_diff", 0.0, "none")

    # Named v8 presets (locked operating points; fxc_mode="iso_pgg" normalizes to 0)
    v8 = TenXCV7.v8(mol)
    assert (v8.a_sr, v8.omega_x, v8.omega_lo, v8.omega_hi) == (0.40, 0.35, 0.45, 2.60)
    assert (v8.c_mr_os, v8.sigma2, v8.mr_mode, v8.mr_beta, v8.unpaired_sosex, v8.fxc_mode) == (
        1.0, 0.0, "log_rpa", 0.85, "vh_res_w2", 0
    )
    v8tm = TenXCV7.v8_tm(mol)
    assert (v8tm.a_sr, v8tm.omega_x, v8tm.omega_lo, v8tm.omega_hi) == (0.45, 0.28, 0.45, 2.60)
    assert (v8tm.c_mr_os, v8tm.sigma2, v8tm.mr_mode, v8tm.mr_beta, v8tm.unpaired_sosex, v8tm.fxc_mode) == (
        1.0, 0.0, "log_rpa", 1.00, "vh_res_w2", 0
    )

    # Reject invalid mr_beta <= 0 or non-finite in constructor and after mutation
    for bad in (0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="mr_beta"):
            TenXCV7.v8(mol, mr_beta=bad)

    tx = TenXCV7.v8(mol)
    tx.mr_beta = -1.0
    with pytest.raises(ValueError, match="mr_beta"):
        tx.run_scf_only()
    with pytest.raises(ValueError, match="mr_beta"):
        tx.kernel()

    # Reject unknown unpaired_sosex string and verify dynamic sosex_mode resolution on post-init mutation
    with pytest.raises(ValueError, match="unpaired_sosex"):
        TenXCV7.v8(mol, unpaired_sosex="invalid_mode")
    tx_mut = TenXCV7.v8(mol)
    assert tx_mut.sosex_mode == 1
    tx_mut.unpaired_sosex = "none"
    assert tx_mut.sosex_mode == 0
    tx_mut.unpaired_sosex = "vh_res_w2"
    assert tx_mut.sosex_mode == 1
    tx_mut.unpaired_sosex = "invalid_mode"
    with pytest.raises(ValueError, match="unpaired_sosex"):
        _ = tx_mut.sosex_mode

    # Conservative PES guardrail: fail closed on UKS correlated grad when unpaired_sosex is active
    mol_rad = gto.M(atom="O 0 0 0; H 0 0 0.97", basis="def2-svp", spin=1, verbose=0)
    with TenXCV7.v8(mol_rad, grid_level=1, dyson_grid_level=0, lr_compress=0.0) as tx_rad:
        tx_rad.run_scf_only()
        with pytest.raises(NotImplementedError, match="unpaired_sosex"):
            tx_rad.nuc_grad(correlated=True)
    release_cached_devices()


def test_v8_xc_analytical_derivatives_and_exact_log_rpa_numpy_parity():
    """Verify RKS & UKS XC derivatives for kV72MrLogRpa and <1e-10 Ha GPU vs NumPy Log-RPA parity."""
    rng = np.random.default_rng(31)

    # 1) RKS XC analytical derivative on H2O
    mol_w = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0)
    mf = scf.RHF(mol_w).run()
    x0 = np.sqrt(2.0) * mf.mo_coeff[:, :5]
    dx = rng.standard_normal(x0.shape)
    dx /= np.linalg.norm(dx)
    with TenXCV7.v8(mol_w, mr_beta=0.65, grid_level=2, dyson_grid_level=0).build() as tx:
        tx._sync_v72_xc()
        vc, _, _ = _vxc_v7_rks(tx.fit_j, x0, x_scale=0.65, c_scale=1.0, omega_x=0.40, omega_lo=0.45, omega_hi=2.60, c_mr_os=1.0)
        h = 1e-6
        _, ep, _ = _vxc_v7_rks(tx.fit_j, x0 + h * dx, x_scale=0.65, c_scale=1.0, omega_x=0.40, omega_lo=0.45, omega_hi=2.60, c_mr_os=1.0)
        _, em, _ = _vxc_v7_rks(tx.fit_j, x0 - h * dx, x_scale=0.65, c_scale=1.0, omega_x=0.40, omega_lo=0.45, omega_hi=2.60, c_mr_os=1.0)
        fd = (ep - em) / (2.0 * h)
        an = 2.0 * float(np.sum(dx * (vc @ x0)))
        assert abs(fd - an) < 1e-8 * max(1.0, abs(an))
    release_cached_devices()

    # 2) UKS XC analytical derivative on O2 triplet
    mol_o2 = gto.M(atom="O 0 0 0; O 0 0 1.208", basis="def2-svp", spin=2, verbose=0)
    mf_u = scf.UHF(mol_o2).run()
    xa, xb = mf_u.mo_coeff[0][:, :9], mf_u.mo_coeff[1][:, :7]
    dxa = rng.standard_normal(xa.shape); dxa /= np.linalg.norm(dxa)
    dxb = rng.standard_normal(xb.shape); dxb /= np.linalg.norm(dxb)
    with TenXCV7.v8(mol_o2, mr_beta=1.35, grid_level=2, dyson_grid_level=0, unrestricted=True).build() as txu:
        txu._sync_v72_xc()
        va, vb, _, _ = _vxc_v7_uks(txu.fit_j, xa, xb, x_scale=0.65, c_scale=1.0, omega_x=0.40, omega_lo=0.45, omega_hi=2.60, c_mr_os=1.0)
        h = 1e-6
        _, _, epu, _ = _vxc_v7_uks(txu.fit_j, xa + h * dxa, xb + h * dxb, x_scale=0.65, c_scale=1.0, omega_x=0.40, omega_lo=0.45, omega_hi=2.60, c_mr_os=1.0)
        _, _, emu, _ = _vxc_v7_uks(txu.fit_j, xa - h * dxa, xb - h * dxb, x_scale=0.65, c_scale=1.0, omega_x=0.40, omega_lo=0.45, omega_hi=2.60, c_mr_os=1.0)
        fdu = (epu - emu) / (2.0 * h)
        anu = 2.0 * (float(np.sum(dxa * (va @ xa))) + float(np.sum(dxb * (vb @ xb))))
        assert abs(fdu - anu) < 1e-8 * max(1.0, abs(anu))
    release_cached_devices()

    # 3) Exact FP64 NumPy parity for RKS Log-RPA (He, H2O, near-cancellation omega_hi=0.50 vs 0.45)
    for name, mol_t, olo, ohi, beta in [
        ("He", gto.M(atom="He 0 0 0", basis="def2-tzvp", verbose=0), 0.45, 2.60, 0.65),
        ("H2O", mol_w, 0.45, 2.60, 0.75),
        ("H2O_near_cancel", mol_w, 0.45, 0.50, 1.25),
    ]:
        with TenXCV7.v8(
            mol_t, omega_lo=olo, omega_hi=ohi, mr_beta=beta, grid_level=2, dyson_grid_level=0,
            nomega=16, frozen_core=False, ozaki_slices=0, use_thc="off",
        ) as t:
            r = t.kernel()
        release_cached_devices()
        no = mol_t.nelectron // 2
        co, cv = r.mo_coeff[:, :no], r.mo_coeff[:, no:]
        eo, ev = r.mo_energy[:no], r.mo_energy[no:]
        dmin = max(1e-4, float(ev.min() - eo.max()))
        dmax = max(dmin + 1.0, float(ev.max() - eo.min()))
        om, wt = imaginary_freq_quadrature(16, dmin, dmax)
        ref_hi, ref_lo, ref_diff = _exact_log_rpa_ref(mol_t, co, cv, eo, ev, co, cv, eo, ev, olo, ohi, beta, om, wt)
        assert abs(r.e_c_os_hi - ref_hi) < 1e-10, f"{name} Log-RPA(V_hi) mismatch"
        assert abs(r.e_c_os_lo - ref_lo) < 1e-10, f"{name} Log-RPA(V_lo) mismatch"
        assert abs(r.e_c_mr_os - ref_diff) < 1e-10, f"{name} Log-RPA diff mismatch"

    # 4) Exact FP64 NumPy parity for UKS Log-RPA on open-shell O2
    with TenXCV7.v8(
        mol_o2, mr_beta=0.75, grid_level=2, dyson_grid_level=0, nomega=16,
        frozen_core=False, ozaki_slices=0, use_thc="off", unrestricted=True,
    ) as to2:
        ro2 = to2.kernel()
    release_cached_devices()
    na, nb = mol_o2.nelec
    ca, cb = ro2.mo_coeff
    ea, eb = ro2.mo_energy
    dmin = max(1e-4, min(float(ea[na:].min() - ea[:na].max()), float(eb[nb:].min() - eb[:nb].max())))
    dmax = max(dmin + 1.0, max(float(ea[na:].max() - ea[:na].min()), float(eb[nb:].max() - eb[:nb].min())))
    om, wt = imaginary_freq_quadrature(16, dmin, dmax)
    ref_hi, ref_lo, ref_diff = _exact_log_rpa_ref(
        mol_o2, ca[:, :na], ca[:, na:], ea[:na], ea[na:],
        cb[:, :nb], cb[:, nb:], eb[:nb], eb[nb:],
        0.45, 2.60, 0.75, om, wt,
    )
    assert abs(ro2.e_c_mr_os - ref_diff) < 1e-10, f"O2 UKS Log-RPA mismatch: {ro2.e_c_mr_os} vs {ref_diff}"


def test_v8_invariants_sosex_and_ri_tiled_thc():
    """Verify exact 1e=0, RKS==UKS, He2+ 1A-i==0, (NH3)2+ 1A-i RI==Tiled==THC, and 5-class 100 A size-consistency."""
    # 1) Exact 1-electron = 0 (H, H2+)
    for atom, chg in [("H 0 0 0", 0), ("H 0 0 0; H 0 0 2.0", 1)]:
        m1 = gto.M(atom=atom, basis="def2-svp", charge=chg, spin=1, verbose=0)
        with TenXCV7.v8(m1, grid_level=2, dyson_grid_level=1, frozen_core=False, ozaki_slices=0) as t1:
            r1 = t1.kernel()
        release_cached_devices()
        assert r1.converged
        assert abs(r1.e_c_dyson) < 1e-12
        assert abs(r1.e_c_mr_os) < 1e-12
        assert abs(r1.e_c_sosex) < 1e-12

    # 2) Closed-shell RKS == UKS on H2O (e_c_sosex == 0)
    mol_w = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0)
    pkw = dict(grid_level=2, dyson_grid_level=1, use_thc="off", ozaki_slices=0, single_switch=None, lr_compress=0.0, conv_tol=1e-13, conv_tol_grad=1e-10)
    with TenXCV7.v8(mol_w, unrestricted=False, **pkw) as tr:
        rr = tr.kernel()
    release_cached_devices()
    with TenXCV7.v8(mol_w, unrestricted=True, **pkw) as tu:
        ru = tu.kernel()
    release_cached_devices()
    assert abs(rr.e_tot - ru.e_tot) < 1e-9
    assert abs(rr.e_c_mr_os - ru.e_c_mr_os) < 1e-11
    assert abs(ru.e_c_sosex) < 1e-12

    # 3) Exact He2+ cancellation for 1A-i (vh_res_w2)
    mol_he2 = gto.M(atom="He 0 0 0; He 0 0 1.08", basis="def2-tzvp", charge=1, spin=1, verbose=0)
    with TenXCV7.v8(mol_he2, grid_level=3, dyson_grid_level=1, ozaki_slices=0) as the2:
        rhe2 = the2.kernel()
    release_cached_devices()
    assert rhe2.converged and abs(rhe2.e_c_sosex) < 1e-9

    # 4) Open-shell (NH3)2+ RI in-core == RI tiled == THC for Log-RPA + 1A-i
    mol_nh3_2 = gto.M(
        atom=(
            "N 0.000000 0.000000 1.084699; H 0.946950 0.000000 1.441819; "
            "H -0.473475 0.820083 1.441819; H -0.473475 -0.820083 1.441819; "
            "N 0.000000 0.000000 -1.084699; H -0.946950 0.000000 -1.441819; "
            "H 0.473475 -0.820083 -1.441819; H 0.473475 0.820083 -1.441819"
        ),
        basis="def2-svp", charge=1, spin=1, verbose=0,
    )
    tkw = dict(grid_level=2, dyson_grid_level=1, ozaki_slices=0, single_switch=None, lr_compress=0.0, conv_tol=1e-12, conv_tol_grad=1e-10)
    os.environ["LOUPDFT_V7_RI_TILED"] = "0"
    try:
        with TenXCV7.v8(mol_nh3_2, use_thc="off", **tkw) as tri:
            r_ri = tri.kernel()
        release_cached_devices()
        os.environ["LOUPDFT_V7_RI_TILED"] = "1"
        with TenXCV7.v8(mol_nh3_2, use_thc="off", **tkw) as tti:
            r_ti = tti.kernel()
        release_cached_devices()
    finally:
        os.environ.pop("LOUPDFT_V7_RI_TILED", None)

    with TenXCV7.v8(mol_nh3_2, use_thc="on", **tkw) as tthc:
        r_thc = tthc.kernel()
        assert tthc.used_thc is True
    release_cached_devices()
    assert r_ri.e_c_sosex > 1e-3 and r_ri.e_c_sosex < 5e-3
    assert abs(r_ri.e_c_mr_os - r_ti.e_c_mr_os) < 1e-11
    assert abs(r_ri.e_c_sosex - r_ti.e_c_sosex) < 1e-11
    assert abs(r_ri.e_c_mr_os - r_thc.e_c_mr_os) < 5e-4
    assert abs(r_ri.e_c_sosex - r_thc.e_c_sosex) < 5e-4

    # 5) 100 A size-consistency across all 4 dimer classes (nonpolar closed+closed, open+closed, open+open BS M_S=0, He2+...He2+)
    R = 100.0
    BOHR = 0.529177210903
    ch4 = [
        ("C", (0.0, 0.0, 0.0)),
        ("H", (0.629, 0.629, 0.629)),
        ("H", (-0.629, -0.629, 0.629)),
        ("H", (-0.629, 0.629, -0.629)),
        ("H", (0.629, -0.629, -0.629)),
    ]
    ch3 = [
        ("C", (0.0, 0.0, 0.0)),
        ("H", (1.079, 0.0, 0.0)),
        ("H", (-0.5395, 0.93444, 0.0)),
        ("H", (-0.5395, -0.93444, 0.0)),
    ]
    he2 = [("He", (0.0, 0.0, 0.0)), ("He", (0.0, 0.0, 1.08))]
    shift = lambda atoms: [(sym, (x, y, z + R)) for sym, (x, y, z) in atoms]

    def _eval(mol, *, unres, dm0=None):
        with TenXCV7.v8(
            mol, unrestricted=unres, grid_level=2, dyson_grid_level=1, nomega=20,
            lr_compress=0.0, single_switch=None, ozaki_slices=0, conv_tol=1e-12, conv_tol_grad=1e-10,
        ) as tx:
            r = tx.kernel(dm0=dm0)
            dm = tx.make_rdm1()
        release_cached_devices()
        return r, dm

    # (a) closed+closed: CH4 ... CH4
    ra, _ = _eval(gto.M(atom=ch4, basis="def2-svp", verbose=0), unres=False)
    rab, _ = _eval(gto.M(atom=ch4 + shift(ch4), basis="def2-svp", verbose=0), unres=False)
    assert abs(rab.e_tot - 2.0 * ra.e_tot) < 1e-6

    # (b) open+closed: CH4 ... CH3
    mc = gto.M(atom=ch4, basis="def2-svp", verbose=0)
    mo = gto.M(atom=ch3, basis="def2-svp", charge=0, spin=1, verbose=0)
    rc, dmc = _eval(mc, unres=True)
    ro, dmo = _eval(mo, unres=True)
    n1, n2 = mc.nao, mo.nao
    dm0 = np.zeros((2, n1 + n2, n1 + n2))
    dm0[0, :n1, :n1], dm0[1, :n1, :n1] = dmc[0], dmc[1]
    dm0[0, n1:, n1:], dm0[1, n1:, n1:] = dmo[0], dmo[1]
    roc, _ = _eval(gto.M(atom=ch4 + shift(ch3), basis="def2-svp", charge=0, spin=1, verbose=0), unres=True, dm0=dm0)
    assert abs(roc.e_tot - (rc.e_tot + ro.e_tot)) < 1e-6

    # (c) open+open broken-symmetry M_S=0: CH3_up ... CH3_dn
    na1 = mo.nao
    dm0_bs = np.zeros((2, 2 * na1, 2 * na1))
    dm0_bs[0, :na1, :na1], dm0_bs[1, :na1, :na1] = dmo[0], dmo[1]
    dm0_bs[0, na1:, na1:], dm0_bs[1, na1:, na1:] = dmo[1], dmo[0]
    rbs, _ = _eval(gto.M(atom=ch3 + shift(ch3), basis="def2-svp", charge=0, spin=0, verbose=0), unres=True, dm0=dm0_bs)
    assert abs(rbs.e_tot - 2.0 * ro.e_tot) < 1e-6
    assert abs(rbs.e_c_sosex - 2.0 * ro.e_c_sosex) < 1e-8

    # (d) He2+(A)...He2+(B) M_S=0 BS (subtract exact +1/R_bohr monopole repulsion; correlation strictly additive & SOSEX==0)
    mhe = gto.M(atom=he2, basis="def2-svp", charge=1, spin=1, verbose=0)
    rhe, dmhe = _eval(mhe, unres=True)
    nhe = mhe.nao
    dm0_he = np.zeros((2, 2 * nhe, 2 * nhe))
    dm0_he[0, :nhe, :nhe], dm0_he[1, :nhe, :nhe] = dmhe[0], dmhe[1]
    dm0_he[0, nhe:, nhe:], dm0_he[1, nhe:, nhe:] = dmhe[1], dmhe[0]
    rdhe, _ = _eval(gto.M(atom=he2 + shift(he2), basis="def2-svp", charge=2, spin=0, verbose=0), unres=True, dm0=dm0_he)
    assert abs((rdhe.e_tot - 2.0 * rhe.e_tot) - 1.0 / (R / BOHR)) < 1e-5
    assert abs(rdhe.e_c_dyson - 2.0 * rhe.e_c_dyson) < 1e-6
    assert abs(rdhe.e_c_mr_os - 2.0 * rhe.e_c_mr_os) < 1e-7
    assert abs(rdhe.e_c_sosex) < 1e-6

    # (e) High-spin ferromagnetic identical-radical dimers at 100 A: CH3_up...CH3_up (spin=2), NH2_up...NH2_up (spin=2), O2...O2 (spin=4)
    # Directly tests #100 unitarily-invariant projector contraction Tr[A_kl B_kl] under degenerate syevd eigenvectors!
    nh2 = [("N", (0.0, 0.0, 0.0)), ("H", (0.0, 0.806, 0.635)), ("H", (0.0, -0.806, 0.635))]
    o2 = [("O", (0.0, 0.0, 0.0)), ("O", (0.0, 0.0, 1.208))]
    for atoms_m, spn_m in [(ch3, 1), (nh2, 1), (o2, 2)]:
        mm = gto.M(atom=atoms_m, basis="def2-svp", spin=spn_m, verbose=0)
        rm, dmm = _eval(mm, unres=True)
        assert rm.converged
        nm_ao = mm.nao
        dm0_fm = np.zeros((2, 2 * nm_ao, 2 * nm_ao))
        dm0_fm[0, :nm_ao, :nm_ao], dm0_fm[1, :nm_ao, :nm_ao] = dmm[0], dmm[1]
        dm0_fm[0, nm_ao:, nm_ao:], dm0_fm[1, nm_ao:, nm_ao:] = dmm[0], dmm[1]  # same spin (ferromagnetic!)
        rd_fm, _ = _eval(gto.M(atom=atoms_m + shift(atoms_m), basis="def2-svp", spin=2 * spn_m, verbose=0), unres=True, dm0=dm0_fm)
        assert rd_fm.converged
        assert abs(rd_fm.e_c_sosex - 2.0 * rm.e_c_sosex) < 1e-8, (
            f"Ferromagnetic 100A SOSEX size-consistency failed (spin={2*spn_m}): "
            f"dimer={rd_fm.e_c_sosex:.10f}, 2*mono={2.0*rm.e_c_sosex:.10f}"
        )
        assert abs(rd_fm.e_c_mr_os - 2.0 * rm.e_c_mr_os) < 1e-7
        assert abs(rd_fm.e_tot - 2.0 * rm.e_tot) < 5e-6


def test_v8_grad_fd_and_giao_nmr_gauge_invariance():
    """Verify exact analytic correlated nuclear gradient (RI & THC) vs central FD and GIAO NMR gauge invariance."""
    z0 = 1.128
    bohr = 0.529177210903
    h_bohr = 1e-4
    h_ang = h_bohr * bohr

    for use_thc in (False, True):
        gkw = dict(
            use_thc="on" if use_thc else "off", lr_compress=0.0, single_switch=None,
            ozaki_slices=0, grid_level=3, dyson_grid_level=1, conv_tol=1e-12,
        )
        m0 = gto.M(atom=f"C 0 0 0; O 0 0 {z0:.12f}", basis="def2-svp", verbose=0)
        with TenXCV7.v8(m0, **gkw) as tx:
            tx.kernel()
            g_an = tx.nuc_grad(correlated=True, ralda_mode=2, use_thc=use_thc, tol=1e-11)
        release_cached_devices()

        def _e(z_ang):
            m = gto.M(atom=f"C 0 0 0; O 0 0 {z_ang:.12f}", basis="def2-svp", verbose=0)
            with TenXCV7.v8(m, **gkw) as t:
                r = t.kernel()
            release_cached_devices()
            return r.e_tot

        g_fd = (_e(z0 + h_ang) - _e(z0 - h_ang)) / (2.0 * h_bohr)
        assert abs(g_an[1, 2] - g_fd) < 5e-7, f"v8 grad (thc={use_thc}) mismatch: an={g_an[1,2]:.10f}, fd={g_fd:.10f}"

    # GIAO NMR gauge-origin invariance on HF
    mol0 = gto.M(atom="H 0 0 0; F 0 0 0.917", basis="def2-svp", verbose=0)
    mol1 = gto.M(atom="H 3.1 -2.4 1.7; F 3.1 -2.4 2.617", basis="def2-svp", verbose=0)
    nkw = dict(lr_compress=0.0, single_switch=None, ozaki_slices=0, grid_level=2, dyson_grid_level=1, conv_tol=1e-11)
    with TenXCV7.v8(mol0, **nkw) as t0:
        t0.kernel()
        s0 = t0.giao_shielding(ralda_mode=2, tol=1e-10)
    release_cached_devices()
    with TenXCV7.v8(mol1, **nkw) as t1:
        t1.kernel()
        s1 = t1.giao_shielding(ralda_mode=2, tol=1e-10)
    release_cached_devices()
    err_g = float(np.max(np.abs(s0 - s1)))
    assert err_g < 1e-4, f"v8 GIAO NMR gauge invariance error = {err_g:.3e} ppm"
