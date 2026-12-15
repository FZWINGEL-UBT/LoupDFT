"""Verification suite for TenXC v7.2 molecular physics extensions:
  1) sigma^2 == 4.0 complement consistency lock (Shee et al., JPCL 12, 12084 (2021)).
  2) Design A: Two-scale exact exchange a_8(r) = a_sr + (1-a_sr)*erf(omega_x*r) - delta*erfc(omega_f*r)
     (Henderson, Izmaylov, Scuseria & Savin, J. Chem. Phys. 128, 194105 (2008)).
  3) Design B: Difference of resummed opposite-spin rings E_MR^{v7.2} = c * [R_OS(V_hi) - R_OS(V_lo)]
     with matched 3D UEG short-range complement (Perdew & Wang PRB 1992; Toulouse et al. PRA 2004).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from pyscf import df, gto, scf

from loupdft.tenxc import imaginary_freq_quadrature
from loupdft.tenxc_v7 import (
    V7_DIFF_SIGMA2,
    TenXCV7,
    _vxc_v7_rks,
    _vxc_v7_uks,
)


def _exact_ring_diff_ref_rks(mol, co, cv, eo, ev, omega_lo, omega_hi, omegas, weights):
    """Independent FP64 NumPy reference for R_OS(V_hi) - R_OS(V_lo) on the J-metric auxiliary basis."""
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

    v_lo = v_aux(omega_lo)
    v_hi = v_aux(omega_hi)
    int3c = df.incore.aux_e2(mol, auxmol, intor="int3c2e")
    b = np.einsum("uvP,ui,va->iaP", int3c, co, cv, optimize=True).reshape(co.shape[1] * cv.shape[1], auxmol.nao) @ jih
    d = (ev[None, :] - eo[:, None]).ravel()

    def r_os_at(vmat):
        ev_v, uv = np.linalg.eigh(vmat)
        lv = uv * np.sqrt(np.maximum(ev_v, 0.0))[None, :]
        acc = 0.0
        for wv, ww in zip(omegas, weights):
            chi = 4.0 * d / (d * d + wv * wv)
            pi0 = (b * chi[:, None]).T @ b
            m = lv.T @ pi0 @ lv
            em = np.maximum(np.linalg.eigvalsh(0.5 * (m + m.T)), 0.0)
            e_tot = float(np.sum(np.log1p(em) - em))
            e_ss = 2.0 * float(np.sum(np.log1p(0.5 * em) - 0.5 * em))
            acc += (ww / (2.0 * math.pi)) * (e_tot - e_ss)
        return acc

    r_hi = r_os_at(v_hi)
    r_lo = r_os_at(v_lo)
    return r_hi, r_lo, r_hi - r_lo


def _exact_ring_diff_ref_uks(mol, coa, cva, eoa, eva, cob, cvb, eob, evb, omega_lo, omega_hi, omegas, weights):
    """Independent FP64 NumPy reference for UKS R_OS(V_hi) - R_OS(V_lo)."""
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

    def r_os_at(vmat):
        ev_v, uv = np.linalg.eigh(vmat)
        lv = uv * np.sqrt(np.maximum(ev_v, 0.0))[None, :]
        acc = 0.0
        for wv, ww in zip(omegas, weights):
            pia = (ba * (2.0 * da / (da * da + wv * wv))[:, None]).T @ ba
            pib = (bb * (2.0 * db / (db * db + wv * wv))[:, None]).T @ bb
            ma = lv.T @ pia @ lv
            mb = lv.T @ pib @ lv
            ema = np.maximum(np.linalg.eigvalsh(0.5 * (ma + ma.T)), 0.0)
            emb = np.maximum(np.linalg.eigvalsh(0.5 * (mb + mb.T)), 0.0)
            emt = np.maximum(np.linalg.eigvalsh(0.5 * (ma + mb + (ma + mb).T)), 0.0)
            acc += (ww / (2.0 * math.pi)) * (
                float(np.sum(np.log1p(emt) - emt))
                - float(np.sum(np.log1p(ema) - ema))
                - float(np.sum(np.log1p(emb) - emb))
            )
        return acc

    r_hi = r_os_at(v_hi)
    r_lo = r_os_at(v_lo)
    return r_hi, r_lo, r_hi - r_lo


def test_sigma2_consistency_lock_and_intact_presets():
    """Verify sigma2 == 4.0 lock for mr_mode='diff' and untouched v7_0 / v7_1 / v7_1_tm controls."""
    mol = gto.M(atom="H 0 0 0; F 0 0 0.917", basis="def2-svp", verbose=0)

    # Named v7 presets must remain completely untouched
    c0 = TenXCV7.v7_0(mol)
    assert (c0.a_sr, c0.omega_x, c0.omega_lo, c0.omega_hi, c0.c_mr_os, c0.sigma2, c0.mr_mode, c0.delta_srx, c0.omega_f) == (
        0.25, 0.38, 0.45, 2.60, 0.65, 4.0, "diff", 0.0, 0.0
    )
    c1 = TenXCV7.v7_1(mol)
    assert (c1.a_sr, c1.omega_x, c1.omega_lo, c1.omega_hi, c1.c_mr_os, c1.sigma2, c1.mr_mode, c1.delta_srx, c1.omega_f) == (
        0.35, 0.40, 0.45, 2.60, 0.65, 4.0, "diff", 0.0, 0.0
    )
    ctm = TenXCV7.v7_1_tm(mol)
    assert (ctm.a_sr, ctm.omega_x, ctm.omega_lo, ctm.omega_hi, ctm.mr_mode, ctm.alpha_mr_ring, ctm.delta_srx) == (
        0.25, 0.38, 0.52, 2.20, "ring", 1.0, 0.0
    )
    c2 = TenXCV7.v7_2(mol)
    assert (c2.a_sr, c2.omega_x, c2.omega_lo, c2.omega_hi, c2.c_mr_os, c2.sigma2, c2.mr_mode, c2.delta_srx, c2.omega_f) == (
        0.35, 0.40, 0.45, 2.60, 0.65, 4.0, "diff", 0.0, 0.0
    )
    c2tm = TenXCV7.v7_2_tm(mol)
    assert (c2tm.a_sr, c2tm.omega_x, c2tm.omega_lo, c2tm.omega_hi, c2tm.c_mr_os, c2tm.sigma2, c2tm.mr_mode, c2tm.delta_srx) == (
        0.25, 0.38, 0.52, 2.20, 1.0, 0.0, "ring_diff", 0.0
    )

    # Reject inconsistent sigma2 != 4.0 when mr_mode='diff' has active mid-range coupling
    for bad_s2 in (0.0, 1.0, 2.5, 8.0, -1.0):
        with pytest.raises(ValueError, match="sigma2"):
            TenXCV7(mol, mr_mode="diff", c_mr_os=0.65, omega_lo=0.45, omega_hi=2.60, sigma2=bad_s2)

    # Mutating sigma2 after construction must also be rejected before SCF / correlation / response
    tx = TenXCV7(mol, mr_mode="diff", c_mr_os=0.65, sigma2=V7_DIFF_SIGMA2)
    tx.sigma2 = 2.0
    with pytest.raises(ValueError, match="sigma2"):
        tx.run_scf_only()
    with pytest.raises(ValueError, match="sigma2"):
        tx.kernel()

    # Non-diff modes or disabled MR must allow arbitrary sigma2 without error
    assert TenXCV7(mol, mr_mode="none", sigma2=0.0).mr_mode == "none"
    assert TenXCV7(mol, mr_mode="ring", sigma2=0.0).mr_mode == "ring"
    assert TenXCV7(mol, mr_mode="ring_diff", sigma2=0.0).mr_mode == "ring_diff"
    assert TenXCV7(mol, mr_mode="diff", c_mr_os=0.0, sigma2=1.0).c_mr_os == 0.0

    # Two-scale SR exchange requires omega_f > 0 when delta_srx != 0
    with pytest.raises(ValueError, match="omega_f"):
        TenXCV7(mol, delta_srx=0.10, omega_f=0.0)


def test_two_scale_xc_derivatives_and_exact_identity():
    """Verify exact analytical derivatives of two-scale SR exchange (RKS & UKS) and omega_f==omega_x identity."""
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0)
    mf = scf.RHF(mol).run()
    x0 = np.sqrt(2.0) * mf.mo_coeff[:, :5]
    rng = np.random.default_rng(17)
    dx = rng.standard_normal(x0.shape)
    dx /= np.linalg.norm(dx)

    with TenXCV7(mol, a_sr=0.35, omega_x=0.40, delta_srx=0.10, omega_f=0.80, grid_level=1, dyson_grid_level=0).build() as tx:
        tx._sync_v72_xc()
        v0, e0, _ = _vxc_v7_rks(tx.fit_j, x0, x_scale=0.65, c_scale=1.0, omega_x=0.40, omega_lo=0.45, omega_hi=2.60, c_mr_os=0.65)
        h = 1e-6
        _, ep, _ = _vxc_v7_rks(tx.fit_j, x0 + h * dx, x_scale=0.65, c_scale=1.0, omega_x=0.40, omega_lo=0.45, omega_hi=2.60, c_mr_os=0.65)
        _, em, _ = _vxc_v7_rks(tx.fit_j, x0 - h * dx, x_scale=0.65, c_scale=1.0, omega_x=0.40, omega_lo=0.45, omega_hi=2.60, c_mr_os=0.65)
        fd = (ep - em) / (2.0 * h)
        an = 2.0 * float(np.sum(dx * (v0 @ x0)))
        assert abs(fd - an) < 1e-7 * max(1.0, abs(an)), f"Two-scale RKS XC deriv mismatch: fd={fd:.10f}, an={an:.10f}"

        # Exact identity when omega_f == omega_x: (x_scale=0.65, delta=0.10, omega_f=0.40) == (x_scale=0.75, delta=0.0)
        tx.fit_j.set_v72_xc(0.10, 0.40, 0)
        v_2s, e_2s, _ = _vxc_v7_rks(tx.fit_j, x0, x_scale=0.65, c_scale=1.0, omega_x=0.40, omega_lo=0.45, omega_hi=2.60, c_mr_os=0.65)
        tx.fit_j.set_v72_xc(0.0, 0.0, 0)
        v_1s, e_1s, _ = _vxc_v7_rks(tx.fit_j, x0, x_scale=0.75, c_scale=1.0, omega_x=0.40, omega_lo=0.45, omega_hi=2.60, c_mr_os=0.65)
        assert abs(e_2s - e_1s) < 1e-13, f"omega_f==omega_x E mismatch: {abs(e_2s - e_1s):.3e}"
        assert float(np.max(np.abs(v_2s - v_1s))) < 1e-13, "omega_f==omega_x V mismatch"

    # UKS analytical derivative + exact identity
    mol_o2 = gto.M(atom="O 0 0 0; O 0 0 1.208", basis="def2-svp", spin=2, verbose=0)
    mf_u = scf.UHF(mol_o2).run()
    xa, xb = mf_u.mo_coeff[0][:, :9], mf_u.mo_coeff[1][:, :7]
    dxa = rng.standard_normal(xa.shape); dxa /= np.linalg.norm(dxa)
    dxb = rng.standard_normal(xb.shape); dxb /= np.linalg.norm(dxb)
    with TenXCV7(mol_o2, a_sr=0.35, omega_x=0.40, delta_srx=0.10, omega_f=1.20, grid_level=1, dyson_grid_level=0, unrestricted=True).build() as txu:
        txu._sync_v72_xc()
        va0, vb0, _, _ = _vxc_v7_uks(txu.fit_j, xa, xb, x_scale=0.65, c_scale=1.0, omega_x=0.40, omega_lo=0.45, omega_hi=2.60, c_mr_os=0.65)
        h = 1e-6
        _, _, epu, _ = _vxc_v7_uks(txu.fit_j, xa + h * dxa, xb + h * dxb, x_scale=0.65, c_scale=1.0, omega_x=0.40, omega_lo=0.45, omega_hi=2.60, c_mr_os=0.65)
        _, _, emu, _ = _vxc_v7_uks(txu.fit_j, xa - h * dxa, xb - h * dxb, x_scale=0.65, c_scale=1.0, omega_x=0.40, omega_lo=0.45, omega_hi=2.60, c_mr_os=0.65)
        fdu = (epu - emu) / (2.0 * h)
        anu = 2.0 * (float(np.sum(dxa * (va0 @ xa))) + float(np.sum(dxb * (vb0 @ xb))))
        assert abs(fdu - anu) < 1e-7 * max(1.0, abs(anu)), f"Two-scale UKS XC deriv mismatch: fd={fdu:.10f}, an={anu:.10f}"


def test_two_scale_screened_direct_vs_dense_erfc_and_invariants():
    """Verify screened direct erfc(omega_f r)/r matches dense reference, zero 3rd stored B, 1-e, RKS==UKS, and size consistency."""
    # 1) Stretched N2...N2 (8 Ang separation) exercises erfc spatial shell-triple & primitive screening!
    mol_far = gto.M(atom="N 0 0 0; N 0 0 1.10; N 0 0 9.10; N 0 0 10.20", basis="def2-svp", verbose=0)
    with TenXCV7.v7_1(
        mol_far, delta_srx=0.10, omega_f=1.20, srx_fit_mode="direct",
        grid_level=2, dyson_grid_level=0, conv_tol=1e-11, single_switch=None, ozaki_slices=0,
    ) as tx_dir:
        tx_dir.build()
        assert tx_dir.fit_xf is not None and tx_dir.fit_xf.direct is True
        assert tx_dir.fit_xf.sparse_bytes == 0, "Direct fit_xf must not keep a 3rd stored B tensor resident!"
        assert tx_dir.fit_xf.b_device_cols == 0, "Direct fit_xf must have 0 device-resident B columns!"
        r_dir = tx_dir.kernel()
    with TenXCV7.v7_1(
        mol_far, delta_srx=0.10, omega_f=1.20, srx_fit_mode="dense",
        grid_level=2, dyson_grid_level=0, conv_tol=1e-11, single_switch=None, ozaki_slices=0,
    ) as tx_den:
        r_den = tx_den.kernel()
    assert r_dir.converged and r_den.converged
    assert abs(r_dir.e_scf - r_den.e_scf) < 1e-10, f"Direct vs dense SCF diff: {abs(r_dir.e_scf - r_den.e_scf):.3e}"
    assert abs(r_dir.e_tot - r_den.e_tot) < 1e-10, f"Direct vs dense tot diff: {abs(r_dir.e_tot - r_den.e_tot):.3e}"

    # 2) Closed-shell RKS == UKS on H2O
    mol_w = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0)
    with TenXCV7.v7_1(mol_w, delta_srx=0.10, omega_f=0.80, grid_level=2, dyson_grid_level=0, unrestricted=False, ozaki_slices=0) as tr:
        rr = tr.kernel()
    with TenXCV7.v7_1(mol_w, delta_srx=0.10, omega_f=0.80, grid_level=2, dyson_grid_level=0, unrestricted=True, ozaki_slices=0) as tu:
        ru = tu.kernel()
    assert abs(rr.e_tot - ru.e_tot) < 1e-7, f"Two-scale RKS vs UKS diff: {abs(rr.e_tot - ru.e_tot):.3e}"

    # 3) 1-electron H & H2+ self-correlation freedom
    for atom, chg in [("H 0 0 0", 0), ("H 0 0 0; H 0 0 2.0", 1)]:
        m1 = gto.M(atom=atom, basis="def2-svp", charge=chg, spin=1, verbose=0)
        with TenXCV7.v7_1(m1, delta_srx=0.10, omega_f=0.80, grid_level=2, dyson_grid_level=0, frozen_core=False, ozaki_slices=0) as t1:
            r1 = t1.kernel()
        assert r1.converged and abs(r1.e_c_dyson) < 1e-12 and r1.e_c_mr_os == 0.0

    # 4) Size consistency at 100 Ang (He...Ne; matches stage0 protocol: dyson_grid_level=1, frozen_core=True)
    m_he = gto.M(atom="He 0 0 0", basis="def2-svp", verbose=0)
    m_ne = gto.M(atom="Ne 0 0 100.0", basis="def2-svp", verbose=0)
    m_ab = gto.M(atom="He 0 0 0; Ne 0 0 100.0", basis="def2-svp", verbose=0)
    kw = dict(
        delta_srx=0.10, omega_f=1.20, grid_level=2, dyson_grid_level=1,
        lr_compress=0.0, conv_tol=1e-11, conv_tol_grad=1e-8, frozen_core=True, ozaki_slices=0,
    )
    with TenXCV7.v7_1(m_he, **kw) as t_he:
        e_he = t_he.kernel().e_tot
    with TenXCV7.v7_1(m_ne, **kw) as t_ne:
        e_ne = t_ne.kernel().e_tot
    with TenXCV7.v7_1(m_ab, **kw) as t_ab:
        e_ab = t_ab.kernel().e_tot
    e_diff = abs(e_ab - (e_he + e_ne))
    assert e_diff < 1e-6, f"Two-scale 100A size consistency error: {e_diff:.3e} Ha"


def test_ring_diff_exact_reference_invariants_and_thc():
    """Verify ring_diff XC derivatives, 1-e limit, exact NumPy ref (RKS/UKS/near-cancel), RKS==UKS, RI==THC, size consistency, dissociation."""
    # 1) RKS & UKS XC analytical derivative with mr_mode='ring_diff'
    mol_w = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0)
    mf = scf.RHF(mol_w).run()
    x0 = np.sqrt(2.0) * mf.mo_coeff[:, :5]
    rng = np.random.default_rng(23)
    dx = rng.standard_normal(x0.shape); dx /= np.linalg.norm(dx)
    with TenXCV7.v7_1(mol_w, mr_mode="ring_diff", sigma2=0.0, grid_level=1, dyson_grid_level=0).build() as tx:
        tx._sync_v72_xc()
        vc, _, _ = _vxc_v7_rks(tx.fit_j, x0, x_scale=0.0, c_scale=1.0, omega_x=0.40, omega_lo=0.45, omega_hi=2.60, c_mr_os=0.65)
        h = 1e-7
        _, ep, _ = _vxc_v7_rks(tx.fit_j, x0 + h * dx, x_scale=0.0, c_scale=1.0, omega_x=0.40, omega_lo=0.45, omega_hi=2.60, c_mr_os=0.65)
        _, em, _ = _vxc_v7_rks(tx.fit_j, x0 - h * dx, x_scale=0.0, c_scale=1.0, omega_x=0.40, omega_lo=0.45, omega_hi=2.60, c_mr_os=0.65)
        assert abs((ep - em) / (2.0 * h) - 2.0 * float(np.sum(dx * (vc @ x0)))) < 1e-9

    # 2) Exact 1-electron H & H2+ limit
    for atom, chg in [("H 0 0 0", 0), ("H 0 0 0; H 0 0 1.5", 1), ("H 0 0 0; H 0 0 5.0", 1)]:
        m1 = gto.M(atom=atom, basis="def2-svp", charge=chg, spin=1, verbose=0)
        with TenXCV7.v7_1(m1, mr_mode="ring_diff", sigma2=0.0, grid_level=2, dyson_grid_level=0, frozen_core=False, ozaki_slices=0) as t1:
            r1 = t1.kernel()
        assert r1.converged and abs(r1.e_c_dyson) < 1e-12 and r1.e_c_mr_os == 0.0

    # 3) Exact FP64 NumPy parity on 2-e He, multi-e H2O, and near-cancellation omega_hi=0.50 vs omega_lo=0.45
    for name, mol_t, olo, ohi in [
        ("He", gto.M(atom="He 0 0 0", basis="def2-tzvp", verbose=0), 0.45, 2.60),
        ("H2O", mol_w, 0.45, 2.60),
        ("H2O_near_cancel", mol_w, 0.45, 0.50),
    ]:
        with TenXCV7.v7_1(mol_t, mr_mode="ring_diff", sigma2=0.0, omega_lo=olo, omega_hi=ohi, grid_level=2, dyson_grid_level=0, nomega=16, frozen_core=False, ozaki_slices=0) as t:
            r = t.kernel()
        nocc = mol_t.nelectron // 2
        co, cv = r.mo_coeff[:, :nocc], r.mo_coeff[:, nocc:]
        eo, ev = r.mo_energy[:nocc], r.mo_energy[nocc:]
        dmin = max(1e-4, float(ev.min() - eo.max()))
        dmax = max(dmin + 1.0, float(ev.max() - eo.min()))
        om, wt = imaginary_freq_quadrature(16, dmin, dmax)
        ref_hi, ref_lo, ref_diff = _exact_ring_diff_ref_rks(mol_t, co, cv, eo, ev, olo, ohi, om, wt)
        assert abs(r.e_c_os_hi - ref_hi) < 1e-10, f"{name} R_OS(V_hi) mismatch: gpu={r.e_c_os_hi:.12f}, ref={ref_hi:.12f}"
        assert abs(r.e_c_os_lo - ref_lo) < 1e-10, f"{name} R_OS(V_lo) mismatch: gpu={r.e_c_os_lo:.12f}, ref={ref_lo:.12f}"
        assert abs(r.e_c_mr_os - ref_diff) < 1e-10, f"{name} ring_diff mismatch: gpu={r.e_c_mr_os:.12f}, ref={ref_diff:.12f}"

    # 4) Exact UKS FP64 NumPy parity on open-shell O2
    mol_o2 = gto.M(atom="O 0 0 0; O 0 0 1.208", basis="def2-svp", spin=2, verbose=0)
    with TenXCV7.v7_1(mol_o2, mr_mode="ring_diff", sigma2=0.0, grid_level=2, dyson_grid_level=0, nomega=16, frozen_core=False, ozaki_slices=0, unrestricted=True) as to2:
        ro2 = to2.kernel()
    na, nb = mol_o2.nelec
    ca, cb = ro2.mo_coeff
    ea, eb = ro2.mo_energy
    dmin = max(1e-4, min(float(ea[na:].min() - ea[:na].max()), float(eb[nb:].min() - eb[:nb].max())))
    dmax = max(dmin + 1.0, max(float(ea[na:].max() - ea[:na].min()), float(eb[nb:].max() - eb[:nb].min())))
    om, wt = imaginary_freq_quadrature(16, dmin, dmax)
    ref_hi, ref_lo, ref_diff = _exact_ring_diff_ref_uks(
        mol_o2, ca[:, :na], ca[:, na:], ea[:na], ea[na:], cb[:, :nb], cb[:, nb:], eb[:nb], eb[nb:], 0.45, 2.60, om, wt
    )
    assert abs(ro2.e_c_mr_os - ref_diff) < 1e-10, f"O2 UKS ring_diff mismatch: gpu={ro2.e_c_mr_os:.12f}, ref={ref_diff:.12f}"

    # 5) Closed-shell RKS == UKS AND RI == THC on H2O
    with TenXCV7.v7_1(mol_w, mr_mode="ring_diff", sigma2=0.0, grid_level=2, dyson_grid_level=0, unrestricted=False, use_thc=False, ozaki_slices=0) as tr:
        rr = tr.kernel()
    with TenXCV7.v7_1(mol_w, mr_mode="ring_diff", sigma2=0.0, grid_level=2, dyson_grid_level=0, unrestricted=True, use_thc=False, ozaki_slices=0) as tu:
        ru = tu.kernel()
    with TenXCV7.v7_1(mol_w, mr_mode="ring_diff", sigma2=0.0, grid_level=2, dyson_grid_level=0, unrestricted=False, use_thc=True, ozaki_slices=0) as tt:
        rt = tt.kernel()
        assert tt.used_thc is True
    assert abs(rr.e_tot - ru.e_tot) < 1e-7, f"ring_diff RKS vs UKS: {abs(rr.e_tot - ru.e_tot):.3e}"
    assert abs(rr.e_c_mr_os - rt.e_c_mr_os) < 5e-5, f"ring_diff RI vs THC: {abs(rr.e_c_mr_os - rt.e_c_mr_os):.3e}"

    # 6) 100 Ang size consistency (He...Ne; matches stage0 protocol: dyson_grid_level=1, frozen_core=True)
    m_he = gto.M(atom="He 0 0 0", basis="def2-svp", verbose=0)
    m_ne = gto.M(atom="Ne 0 0 100.0", basis="def2-svp", verbose=0)
    m_ab = gto.M(atom="He 0 0 0; Ne 0 0 100.0", basis="def2-svp", verbose=0)
    kw = dict(
        mr_mode="ring_diff", sigma2=0.0, grid_level=2, dyson_grid_level=1, nomega=24,
        lr_compress=0.0, conv_tol=1e-11, conv_tol_grad=1e-8, frozen_core=True, ozaki_slices=0,
    )
    with TenXCV7.v7_1(m_he, **kw) as t_he:
        e_he = t_he.kernel().e_tot
    with TenXCV7.v7_1(m_ne, **kw) as t_ne:
        e_ne = t_ne.kernel().e_tot
    with TenXCV7.v7_1(m_ab, **kw) as t_ab:
        e_ab = t_ab.kernel().e_tot
    e_diff = abs(e_ab - (e_he + e_ne))
    assert e_diff < 1e-6, f"ring_diff 100A size consistency error: {e_diff:.3e} Ha"

    # 7) Smooth H2 dissociation curve (finite & strictly increasing from equilibrium to stretched)
    e_curve = []
    for r_ang in (0.74, 1.40, 2.50, 4.00):
        mh2 = gto.M(atom=f"H 0 0 0; H 0 0 {r_ang}", basis="def2-svp", verbose=0)
        with TenXCV7.v7_1(mh2, mr_mode="ring_diff", sigma2=0.0, grid_level=2, dyson_grid_level=0, frozen_core=False, ozaki_slices=0) as th2:
            rh2 = th2.kernel()
            assert rh2.converged and np.isfinite(rh2.e_tot)
            e_curve.append(rh2.e_tot)
    assert e_curve[0] < e_curve[1] < e_curve[2] < e_curve[3], f"Non-monotonic H2 dissociation: {e_curve}"


def test_v72_giao_nmr_gauge_invariance_and_ring_diff_grad_fd():
    """Verify GIAO NMR gauge-origin invariance for Design A & Design B, and exact analytic nuclear gradient for Design B."""
    # 1) GIAO NMR gauge-origin invariance on HF for both Design A (two-scale) and Design B (ring_diff)
    mol0 = gto.M(atom="H 0 0 0; F 0 0 0.917", basis="def2-svp", verbose=0)
    mol1 = gto.M(atom="H 3.1 -2.4 1.7; F 3.1 -2.4 2.617", basis="def2-svp", verbose=0)

    from loupdft._lib import release_cached_devices

    for label, kw in [
        ("two_scale", dict(delta_srx=0.10, omega_f=0.80, lr_compress=0.0, grid_level=2, dyson_grid_level=1, ozaki_slices=0)),
        ("ring_diff", dict(mr_mode="ring_diff", sigma2=0.0, lr_compress=0.0, grid_level=2, dyson_grid_level=1, ozaki_slices=0)),
    ]:
        release_cached_devices()
        with TenXCV7.v7_1(mol0, **kw) as t0:
            t0.kernel()
            s0 = t0.giao_shielding(tol=1e-10)
        release_cached_devices()
        with TenXCV7.v7_1(mol1, **kw) as t1:
            t1.kernel()
            s1 = t1.giao_shielding(tol=1e-10)
        err = float(np.max(np.abs(s0 - s1)))
        assert err < 1e-4, f"{label} GIAO NMR gauge invariance error = {err:.3e} ppm"

    # 2) Exact correlated nuclear gradient vs central FD for ring_diff (include_dyson=False, include_mros=True)
    def eval_ring_diff_energy(z_f: float) -> float:
        m = gto.M(atom=f"H 0 0 0; F 0 0 {z_f:.12f}", basis="def2-svp", verbose=0)
        with TenXCV7.v7_1(m, mr_mode="ring_diff", sigma2=0.0, fxc_mode="drpa", lr_compress=0.0, grid_level=3, dyson_grid_level=1, frozen_core=False, ozaki_slices=0, single_switch=None, conv_tol=1e-11) as t:
            res = t.kernel()
            return res.e_scf + t._corr_mr_weight * res.e_c_mr_os

    z0 = 0.917
    bohr = 0.529177210903
    h_bohr = 1e-4
    h_ang = h_bohr * bohr
    m_hf = gto.M(atom=f"H 0 0 0; F 0 0 {z0:.12f}", basis="def2-svp", verbose=0)
    with TenXCV7.v7_1(m_hf, mr_mode="ring_diff", sigma2=0.0, fxc_mode="drpa", lr_compress=0.0, grid_level=3, dyson_grid_level=1, frozen_core=False, ozaki_slices=0, single_switch=None, conv_tol=1e-11) as t_hf:
        t_hf.kernel()
        g_an = t_hf.nuc_grad(correlated=True, include_dyson=False, include_mros=True, tol=1e-11)
    fd_z = (eval_ring_diff_energy(z0 + h_ang) - eval_ring_diff_energy(z0 - h_ang)) / (2.0 * h_bohr)
    assert abs(g_an[1, 2] - fd_z) < 5e-7, f"ring_diff grad mismatch: an={g_an[1, 2]:.10f}, fd={fd_z:.10f}"
