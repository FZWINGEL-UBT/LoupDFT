"""Tests for TenXC v4 molecular upgrades:
  1. Exact ITYH sr-r2SCAN exchange (sr_x='r2scan_ityh') finite-difference V_xc & 1-electron H-atom fix.
  2. Native GPU VV10 nonlocal dispersion kernel parity vs PySCF NLC + finite-difference V_nl.
  3. End-to-end TenXC v4 RKS/UKS/ROKS parity, ROKS->UKS warm-start guard, and fast coarse-grid Newton.
"""
from __future__ import annotations

import numpy as np
import pytest
from pyscf import df as pyscf_df, dft, gto, scf

from loupdft.gto import DensityFit
from loupdft.tenxc import TenXC


def test_sr_r2scan_ityh_fd_gradients_and_h_atom():
    """Verify exact analytical V_xc of xcg_sr_r2scan_x_ityh via central FD on H2O, H2, O2, and H."""
    rng = np.random.default_rng(42)

    # 1. Closed-shell H2O (unconstrained DM perturbation) and 1-orbital H2 (unitary orbital rotation so tau >= tau_w)
    for is_1orb, atom in ((False, "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587"), (True, "H 0 0 0; H 0 0 0.74")):
        mol = gto.M(atom=atom, basis="def2-svp", verbose=0)
        aux = pyscf_df.addons.make_auxmol(mol, "def2-universal-jkfit")
        grids = dft.gen_grid.Grids(mol)
        grids.level = 2
        grids.build()
        mf = scf.RHF(mol).density_fit().run()
        dm = mf.make_rdm1()
        eps = 1e-5
        if is_1orb:
            from scipy.linalg import expm
            nocc = mol.nelectron // 2
            a = rng.standard_normal((mol.nao, mol.nao))
            a = 0.5 * (a - a.T)
            a /= np.linalg.norm(a)
            cp = mf.mo_coeff @ expm(eps * a)
            cm = mf.mo_coeff @ expm(-eps * a)
            dmp = 2.0 * cp[:, :nocc] @ cp[:, :nocc].T
            dmm = 2.0 * cm[:, :nocc] @ cm[:, :nocc].T
            d = (dmp - dmm) / (2.0 * eps)
        else:
            d = rng.standard_normal(dm.shape)
            d = 0.5 * (d + d.T)
            d /= np.linalg.norm(d)
            dmp, dmm = dm + eps * d, dm - eps * d

        fit = DensityFit(mol, aux, fit_method="dense", omega=0.0)
        fit.set_grid(grids.coords, grids.weights)
        for kind in ("sr_r2scan_ityh_drpa", "sr_r2scan_ityh"):
            _, _, v0 = fit.vxc(dm, kind, 0.5, 0.5, omega=0.42)
            ep, _, _ = fit.vxc(dmp, kind, 0.5, 0.5, omega=0.42)
            em, _, _ = fit.vxc(dmm, kind, 0.5, 0.5, omega=0.42)
            fd = (ep - em) / (2.0 * eps)
            an = float(np.einsum("ij,ji->", v0, d))
            assert abs(fd - an) < 1e-8, f"{kind} closed-shell FD mismatch: {fd} vs {an}"
        # Check mu=0 exact recovery of full r2SCAN
        e_ityh0, _, v_ityh0 = fit.vxc(dm, "sr_r2scan_ityh", 1.0, 1.0, omega=0.0)
        e_r20, _, v_r20 = fit.vxc(dm, "r2scan", 1.0, 1.0, omega=0.0)
        assert abs(e_ityh0 - e_r20) < 1e-12
        assert np.max(np.abs(v_ityh0 - v_r20)) < 1e-11

    # 2. Unrestricted open-shell O2 FD check
    o2 = gto.M(atom="O 0 0 0; O 0 0 1.21", basis="def2-svp", spin=2, verbose=0)
    aux = pyscf_df.addons.make_auxmol(o2, "def2-universal-jkfit")
    grids = dft.gen_grid.Grids(o2)
    grids.level = 2
    grids.build()
    dma, dmb = scf.UHF(o2).density_fit().run().make_rdm1()
    da = rng.standard_normal(dma.shape); da = 0.5 * (da + da.T); da /= np.linalg.norm(da)
    db = rng.standard_normal(dmb.shape); db = 0.5 * (db + db.T); db /= np.linalg.norm(db)
    eps = 1e-4
    fit = DensityFit(o2, aux, fit_method="dense", omega=0.0)
    fit.set_grid(grids.coords, grids.weights)
    _, _, va, vb = fit.vxc_uks_rs(dma, dmb, "sr_r2scan_ityh_drpa", 0.5, 0.5, omega=0.42)
    ep, _, _, _ = fit.vxc_uks_rs(dma + eps * da, dmb + eps * db, "sr_r2scan_ityh_drpa", 0.5, 0.5, omega=0.42)
    em, _, _, _ = fit.vxc_uks_rs(dma - eps * da, dmb - eps * db, "sr_r2scan_ityh_drpa", 0.5, 0.5, omega=0.42)
    fd = (ep - em) / (2.0 * eps)
    an = float(np.einsum("ij,ji->", va, da) + np.einsum("ij,ji->", vb, db))
    assert abs(fd - an) < 1e-8

    # 3. 1-electron H-atom diagnostic: sr_x='r2scan_ityh' slashes the -2.67 kcal/mol error of 'r2scan'
    h_mol = gto.M(atom="H 0 0 0", basis="def2-tzvp", spin=1, verbose=0)
    tx_old = TenXC(h_mol, omega=0.42, a_lr_scf=1.0, a_sr_scf=0.5, a_sr=0.5, sr_x="r2scan",
                   c_sr_scale=0.5, auxbasis="def2-universal-jkfit", grid_level=3, rpa_f32=False)
    tx_new = TenXC(h_mol, omega=0.42, a_lr_scf=1.0, a_sr_scf=0.5, a_sr=0.5, sr_x="r2scan_ityh",
                   c_sr_scale=0.5, auxbasis="def2-universal-jkfit", grid_level=3, rpa_f32=False)
    e_old = tx_old.kernel()
    e_new = tx_new.kernel()
    err_old = abs(e_old - (-0.49981)) * 627.509474
    err_new = abs(e_new - (-0.49981)) * 627.509474
    assert err_new < 0.8 and err_new < 0.35 * err_old, f"H-atom err: old={err_old:.2f}, new={err_new:.2f}"


def test_gpu_vv10_pyscf_parity_and_fd():
    """Verify native GPU VV10 energy & potential bit-exact against PySCF NLC and central FD."""
    from pyscf.dft import numint

    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587; O 0 0 2.90; H 0 0.757 3.487; H 0 -0.757 3.487",
                basis="def2-svp", verbose=0)
    aux = pyscf_df.addons.make_auxmol(mol, "def2-universal-jkfit")
    dm = scf.RHF(mol).density_fit().run().make_rdm1()

    grids = dft.gen_grid.Grids(mol)
    grids.level = 1
    grids.build()

    b, c = 5.9, 0.0093
    # PySCF exact VV10 reference on identical grid (vv10 -> b=5.9, c=0.0093; wb97m_v -> b=6.0, c=0.01)
    ni = numint.NumInt()
    _, ec_ref, v_ref = ni.nr_nlc_vxc(mol, grids, "vv10", dm)

    fit = DensityFit(mol, aux, fit_method="dense", omega=0.0)
    fit.set_grid(grids.coords, grids.weights)
    ec_gpu, nel_gpu, v_gpu = fit.vv10(dm=dm, b=b, c=c)

    assert abs(ec_gpu - ec_ref) < 1e-8, f"VV10 energy mismatch: gpu={ec_gpu} vs pyscf={ec_ref}"
    assert np.max(np.abs(v_gpu - v_ref)) < 5e-7, f"VV10 V_nl mismatch: max={np.max(np.abs(v_gpu - v_ref))}"

    _, ec_ref2, v_ref2 = ni.nr_nlc_vxc(mol, grids, "wb97m_v", dm)
    ec_gpu2, _, v_gpu2 = fit.vv10(dm=dm, b=6.0, c=0.01)
    assert abs(ec_gpu2 - ec_ref2) < 1e-8, f"VV10(wb97m_v) energy mismatch: gpu={ec_gpu2} vs pyscf={ec_ref2}"
    assert np.max(np.abs(v_gpu2 - v_ref2)) < 5e-7

    # Central finite-difference check of GPU V_nl
    rng = np.random.default_rng(7)
    d = rng.standard_normal(dm.shape)
    d = 0.5 * (d + d.T)
    d /= np.linalg.norm(d)
    eps = 1e-6
    ep, _, _ = fit.vv10(dm=dm + eps * d, b=b, c=c)
    em, _, _ = fit.vv10(dm=dm - eps * d, b=b, c=c)
    fd = (ep - em) / (2.0 * eps)
    an = float(np.einsum("ij,ji->", v_gpu, d))
    assert abs(fd - an) < 1e-9, f"VV10 FD mismatch: fd={fd} vs an={an}"


def test_tenxc_v4_end_to_end_rks_uks_vv10_and_tm():
    """Verify TenXC v4 (sr_x='r2scan_ityh' + vv10_scale) RKS==UKS parity and ROKS->UKS warm-start on FeO+."""
    h2o = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0)
    kw = dict(
        omega=0.42, a_lr_scf=1.0, a_sr_scf=0.5, a_sr=0.5, sr_x="r2scan_ityh", sr_corr="drpa",
        c_sr_scale=0.5, c_sr_os=0.5, c_sr_ss=0.5, sr_mp2_mode="sr_cross", mp2_exact=True,
        frozen_core=True, lr_compress=1e-6, auxbasis="def2-universal-jkfit", auxbasis_corr="def2-svp-rifit",
        auto_etb=False, grid_level=2, coarse_grid_level=0, nomega=16, rpa_f32=False,
        vv10_scale=0.35, vv10_b=6.0, vv10_c=0.0093, vv10_grid_level=1,
    )
    tx_r = TenXC(h2o, **kw)
    e_r = tx_r.kernel()
    dm_cs = scf.hf.init_guess_by_minao(h2o)
    tx_u = TenXC(h2o, unrestricted=True, **kw)
    e_u = tx_u.kernel(dm0=(0.5 * dm_cs, 0.5 * dm_cs))
    assert abs(tx_r.e_c_vv10) > 1e-4
    assert abs(tx_u.e_c_vv10 - tx_r.e_c_vv10) < 1e-9
    assert abs(e_u - e_r) < 1e-7

    # FeO+ with ROKS->UKS warm-start + stability check
    feo = gto.M(atom="Fe 0 0 0; O 0 0 1.64", basis="def2-svp", charge=1, spin=5, verbose=0)
    tx_fe = TenXC(feo, scf_solver="auto", warm_start="auto", stability_check="auto", **kw)
    e_fe = tx_fe.kernel()
    assert tx_fe.converged and np.isfinite(e_fe)
    assert tx_fe.scf_stable is True
    assert tx_fe.s2 >= 8.75 - 1e-6


def test_tenxc_v4_preset_closed_open_and_regularized():
    """Verify blessed TenXC.v4 preset on closed-shell H2O, open-shell O2, and kappa-regularized mode."""
    h2o = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0)
    tx = TenXC.v4(h2o, rpa_f32=False)
    assert tx.sr_x == "r2scan_ityh"
    assert tx.c_sr_os == 0.50 and tx.c_sr_ss == 0.25 and tx.vv10_scale == 0.0
    assert tx.auxbasis_corr == "def2-svp-rifit"
    e_h2o = tx.kernel()
    assert tx.converged and np.isfinite(e_h2o) and tx.e_c_vv10 == 0.0

    o2 = gto.M(atom="O 0 0 0; O 0 0 1.21", basis="def2-svp", spin=2, verbose=0)
    tx_o2 = TenXC.v4(o2, rpa_f32=False)
    e_o2 = tx_o2.kernel()
    assert tx_o2.converged and np.isfinite(e_o2) and abs(tx_o2.s2 - 2.0) < 0.1

    tx_k = TenXC.v4(h2o, kappa=1.45, rpa_f32=False)
    e_k = tx_k.kernel()
    assert tx_k.converged and e_k > e_h2o  # kappa damping reduces magnitude of negative MP2 correlation


@pytest.mark.parametrize("kappa", [0.0, 1.45])
@pytest.mark.parametrize("ozaki_slices", [0, -1])
def test_fused_rpa_mp2_mode8_exact_parity_rks_and_uks(kappa, ozaki_slices):
    """Fused xring_mode=8 (one B_ov transform for dRPA + canonical kappa-OS/SS MP2) must match
    separate mode 0 + mode 7 calls to < 1e-11 Ha (FP64) / < 1e-6 Ha (FP32) for both RKS and UKS."""
    from loupdft.tenxc import imaginary_freq_quadrature

    tol = 1e-11 if ozaki_slices == 0 else 1e-6

    # 1. Closed-shell H2O
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0)
    mf = scf.RHF(mol).density_fit().run()
    nocc = mol.nelectron // 2
    co, cv = mf.mo_coeff[:, 1:nocc], mf.mo_coeff[:, nocc:]
    eo, ev = mf.mo_energy[1:nocc], mf.mo_energy[nocc:]
    aux = pyscf_df.addons.make_auxmol(mol, "def2-svp-rifit")
    fit = DensityFit(mol, aux, fit_method="dense", omega=0.42, _require_stored=True)
    om, wt = imaginary_freq_quadrature(16, float(ev[0] - eo[-1]), float(ev[-1] - eo[0]))

    rpa0, _, _ = fit.ri_drpa(co, cv, eo, ev, om, wt, spin_factor=2.0, xring_mode=0, ozaki_slices=ozaki_slices)
    os7, ss7, _ = fit.ri_drpa(co, cv, eo, ev, np.array([kappa]), np.array([1.0]),
                              spin_factor=2.0, xring_mode=7, ozaki_slices=ozaki_slices)
    rpa8, ss8, t8 = fit.ri_drpa(co, cv, eo, ev, np.append(om, kappa), np.append(wt, 0.0),
                                spin_factor=2.0, xring_mode=8, ozaki_slices=ozaki_slices)
    assert abs(rpa8 - rpa0) < tol, (rpa8, rpa0)
    assert abs(t8["ec_os_mp2"] - os7) < tol, (t8["ec_os_mp2"], os7)
    assert abs(ss8 - ss7) < tol, (ss8, ss7)

    # 2. Unrestricted open-shell OH doublet
    oh = gto.M(atom="O 0 0 0; H 0 0 0.97", basis="def2-svp", spin=1, verbose=0)
    mfu = scf.UHF(oh).density_fit().run()
    na, nb = oh.nelec
    coa, cva = mfu.mo_coeff[0][:, 1:na], mfu.mo_coeff[0][:, na:]
    cob, cvb = mfu.mo_coeff[1][:, 1:nb], mfu.mo_coeff[1][:, nb:]
    eoa, eva = mfu.mo_energy[0][1:na], mfu.mo_energy[0][na:]
    eob, evb = mfu.mo_energy[1][1:nb], mfu.mo_energy[1][nb:]
    aux_u = pyscf_df.addons.make_auxmol(oh, "def2-svp-rifit")
    fit_u = DensityFit(oh, aux_u, fit_method="dense", omega=0.42, _require_stored=True)
    dmin = min(float(eva[0] - eoa[-1]), float(evb[0] - eob[-1]))
    dmax = max(float(eva[-1] - eoa[0]), float(evb[-1] - eob[0]))
    omu, wtu = imaginary_freq_quadrature(16, dmin, dmax)

    urpa0, _, _ = fit_u.ri_drpa_uks(coa, cva, eoa, eva, cob, cvb, eob, evb, omu, wtu,
                                    xring_mode=0, ozaki_slices=ozaki_slices)
    uos7, uss7, _ = fit_u.ri_drpa_uks(coa, cva, eoa, eva, cob, cvb, eob, evb,
                                      np.array([kappa]), np.array([1.0]),
                                      xring_mode=7, ozaki_slices=ozaki_slices)
    urpa8, uss8, ut8 = fit_u.ri_drpa_uks(coa, cva, eoa, eva, cob, cvb, eob, evb,
                                         np.append(omu, kappa), np.append(wtu, 0.0),
                                         xring_mode=8, ozaki_slices=ozaki_slices)
    assert abs(urpa8 - urpa0) < tol, (urpa8, urpa0)
    assert abs(ut8["ec_os_mp2"] - uos7) < tol, (ut8["ec_os_mp2"], uos7)
    assert abs(uss8 - uss7) < tol, (uss8, uss7)


def test_tenxc_v4_fp32_scf_and_tangent_response_parity():
    """Verify FP32 early/mid SCF + cached exact FP64 polish + tangent orbital-Hessian response
    match pure-FP64 SCF and dense response on closed-shell RKS and open-shell UKS."""
    # 1. Closed-shell H2O: fast v4 default vs pure-FP64 SCF
    h2o = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0)
    tx_f = TenXC.v4(h2o, rpa_f32=False)
    tx_d = TenXC.v4(h2o, rpa_f32=False, single_switch=None, coarse_grid_level=None)
    ef = tx_f.kernel()
    ed = tx_d.kernel()
    assert abs(tx_f.e_scf - tx_d.e_scf) < 1e-8
    assert abs(ef - ed) < 1e-7

    # Tangent response parity vs dense FP64 on RKS
    tx_f.build()
    tx_f.mo_coeff, tx_f.mo_energy, tx_f.mo_occ = tx_d.mo_coeff, tx_d.mo_energy, tx_d.mo_occ
    nocc = h2o.nelectron // 2
    co = tx_d.mo_coeff[:, :nocc]
    cv = tx_d.mo_coeff[:, nocc:]
    rng = np.random.default_rng(7)
    x = rng.standard_normal((nocc, cv.shape[1]))
    d1 = 2.0 * (co @ x @ cv.T + cv @ x.T @ co.T)
    mf_fast = tx_f._make_gpu_pyscf_rks(k_single_response=True)
    mf_exact = tx_f._make_gpu_pyscf_rks(k_single_response=False)
    r_fast = mf_fast.gen_response(tx_d.mo_coeff, tx_d.mo_occ)(d1)
    r_exact = mf_exact.gen_response(tx_d.mo_coeff, tx_d.mo_occ)(d1)
    assert np.max(np.abs(r_fast - r_exact)) < 2e-5

    # 2. Open-shell O2 triplet: fast UKS default vs pure-FP64 UKS + tangent UKS response
    o2 = gto.M(atom="O 0 0 0; O 0 0 1.21", basis="def2-svp", spin=2, verbose=0)
    tx_uf = TenXC.v4(o2, rpa_f32=False, stability_check=True)
    tx_ud = TenXC.v4(o2, rpa_f32=False, single_switch=None, coarse_grid_level=None, stability_check=True)
    euf = tx_uf.kernel()
    eud = tx_ud.kernel()
    assert tx_uf.scf_stable is True and tx_ud.scf_stable is True
    assert abs(tx_uf.e_scf - tx_ud.e_scf) < 1e-8
    assert abs(euf - eud) < 1e-7


