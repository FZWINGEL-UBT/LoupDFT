"""Track-A unit tests: native GPU unrestricted (UKS) and restricted open-shell (ROKS) TenXC."""
from __future__ import annotations

import numpy as np
import pytest

from loupdft.gto import DensityFit
from loupdft.tenxc import TenXC, imaginary_freq_quadrature


class _null_ctx:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


@pytest.mark.parametrize("kind,pyscf_xc", [("lda", "lda,pw_mod"), ("pbe", "pbe"), ("r2scan", "r2scan")])
def test_vxc_uks_matches_pyscf(kind, pyscf_xc):
    """GPU vxc_uks matches PySCF NumInt nr_uks for open-shell doublet OH, triplet O2, and 1-el H."""
    from pyscf import df, dft, gto

    for atom, spin in [("O 0 0 0; H 0 0 0.97", 1), ("O 0 0 0; O 0 0 1.21", 2), ("H 0 0 0", 1)]:
        mol = gto.M(atom=atom, basis="def2-svp", spin=spin, verbose=0)
        mf = dft.UKS(mol, xc=pyscf_xc)
        mf.grids.level = 2
        mf.kernel()
        dma, dmb = mf.make_rdm1()
        _, exc_ref, (va_ref, vb_ref) = dft.numint.NumInt().nr_uks(mol, mf.grids, pyscf_xc, (dma, dmb))

        na, nb = mol.nelec
        ca = mf.mo_coeff[0][:, :na]
        cb = mf.mo_coeff[1][:, :nb]
        fit = DensityFit(mol, df.addons.make_auxmol(mol, "def2-universal-jkfit"), omega=0.0)
        fit.set_grid(mf.grids.coords, mf.grids.weights)
        exc_gpu, nel_gpu, va_gpu, vb_gpu = fit.vxc_uks_rs(None, None, kind, 1.0, 1.0, factors_a=ca, factors_b=cb)

        assert abs(nel_gpu - mol.nelectron) < 1e-4
        assert abs(exc_gpu - exc_ref) < 1e-8
        np.testing.assert_allclose(va_gpu, va_ref, atol=1e-7, rtol=1e-7)
        if nb > 0:
            np.testing.assert_allclose(vb_gpu, vb_ref, atol=1e-7, rtol=1e-7)


@pytest.mark.parametrize("kind", ["sr_r2scan_drpa", "sr_hjs_drpa", "sr_pbe_drpa"])
def test_vxc_uks_sr_reduces_to_rks_and_matches_fd(kind):
    """Short-range spin-polarized XC reduces exactly to RKS at ra==rb and passes directional FD checks."""
    from pyscf import df, dft, gto, scf

    # 1. Exact reduction to closed-shell vxc on H2O
    mol_cs = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0)
    mf_cs = scf.RHF(mol_cs).run()
    co = mf_cs.mo_coeff[:, : mol_cs.nelectron // 2]
    g_cs = dft.gen_grid.Grids(mol_cs)
    g_cs.level = 2
    g_cs.build()
    fit_cs = DensityFit(mol_cs, df.addons.make_auxmol(mol_cs, "def2-universal-jkfit"), omega=0.0)
    fit_cs.set_grid(g_cs.coords, g_cs.weights)
    e_r, _, v_r = fit_cs.vxc(None, kind, 0.5, 0.5, factors=co * np.sqrt(2.0), omega=0.42)
    e_u, _, va_u, vb_u = fit_cs.vxc_uks_rs(None, None, kind, 0.5, 0.5, factors_a=co, factors_b=co, omega=0.42)
    assert abs(e_u - e_r) < 1e-11
    np.testing.assert_allclose(va_u, v_r, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(vb_u, v_r, atol=1e-10, rtol=1e-10)

    # 2. Directional finite-difference check on open-shell OH
    mol = gto.M(atom="O 0 0 0; H 0 0 0.97", basis="def2-svp", spin=1, verbose=0)
    mf = scf.UHF(mol).run()
    dma, dmb = mf.make_rdm1()
    grids = dft.gen_grid.Grids(mol)
    grids.level = 2
    grids.build()
    fit = DensityFit(mol, df.addons.make_auxmol(mol, "def2-universal-jkfit"), omega=0.0)
    fit.set_grid(grids.coords, grids.weights)
    _, _, va, vb = fit.vxc_uks_rs(dma, dmb, kind, 0.5, 0.5, omega=0.42)

    rng = np.random.default_rng(7)
    da = rng.standard_normal(dma.shape)
    da = 0.5 * (da + da.T)
    db = rng.standard_normal(dmb.shape)
    db = 0.5 * (db + db.T)
    h = 1e-6
    ep, _, _, _ = fit.vxc_uks_rs(dma + h * da, dmb + h * db, kind, 0.5, 0.5, omega=0.42)
    em, _, _, _ = fit.vxc_uks_rs(dma - h * da, dmb - h * db, kind, 0.5, 0.5, omega=0.42)
    fd = (ep - em) / (2.0 * h)
    an = float(np.einsum("ij,ij->", va, da) + np.einsum("ij,ij->", vb, db))
    assert abs(an - fd) < 1e-7 * max(1.0, abs(an))

    # 3. Exact 1-electron self-correlation freedom for sr-r2SCAN on H atom
    if kind == "sr_r2scan_drpa":
        mol_h = gto.M(atom="H 0 0 0", basis="def2-svp", spin=1, verbose=0)
        mf_h = scf.UHF(mol_h).run()
        ca_h = mf_h.mo_coeff[0][:, :1]
        gh = dft.gen_grid.Grids(mol_h)
        gh.level = 2
        gh.build()
        fh = DensityFit(mol_h, df.addons.make_auxmol(mol_h, "def2-universal-jkfit"), omega=0.0)
        fh.set_grid(gh.coords, gh.weights)
        ec_h, _, _, _ = fh.vxc_uks_rs(None, None, kind, 0.0, 1.0, factors_a=ca_h, factors_b=np.zeros((mol_h.nao, 0)),
                                   omega=0.42)
        assert abs(ec_h) < 1e-13


@pytest.mark.parametrize("omega,kappa", [(0.0, 0.0), (0.42, 0.0), (0.0, 1.45), (0.42, 1.45)])
def test_ri_drpa_uks_matches_numpy_and_rks(omega, kappa):
    """GPU ri_drpa_uks (mode 0 dRPA and mode 7 OS+SS MP2) matches independent NumPy reference on OH."""
    from pyscf import df, gto, scf

    mol = gto.M(atom="O 0 0 0; H 0 0 0.97", basis="def2-svp", spin=1, verbose=0)
    mf = scf.UHF(mol).run()
    na, nb = mol.nelec
    coa, cva = mf.mo_coeff[0][:, 1:na], mf.mo_coeff[0][:, na:]
    cob, cvb = mf.mo_coeff[1][:, 1:nb], mf.mo_coeff[1][:, nb:]
    eoa, eva = mf.mo_energy[0][1:na], mf.mo_energy[0][na:]
    eob, evb = mf.mo_energy[1][1:nb], mf.mo_energy[1][nb:]
    aux = df.addons.make_auxmol(mol, "def2-svp-rifit")

    ctx = mol.with_range_coulomb(omega) if omega != 0.0 else _null_ctx()
    actx = aux.with_range_coulomb(omega) if omega != 0.0 else _null_ctx()
    with ctx, actx:
        m = aux.intor("int2c2e")
        j3c = df.incore.aux_e2(mol, aux)
    w, v = np.linalg.eigh(m)
    keep = w > 1e-9
    wmat = v[:, keep] / np.sqrt(w[keep])
    ba = np.einsum("mi,na,mnp->iap", coa, cva, j3c, optimize=True) @ wmat
    bb = np.einsum("mi,na,mnp->iap", cob, cvb, j3c, optimize=True) @ wmat

    # Reference UKS Sylvester dRPA
    dmin = min(float(eva[0] - eoa[-1]), float(evb[0] - eob[-1]))
    dmax = max(float(eva[-1] - eoa[0]), float(evb[-1] - eob[0]))
    om, wt = imaginary_freq_quadrature(16, dmin, dmax)
    drpa_ref = 0.0
    da = eva[None, :] - eoa[:, None]
    db = evb[None, :] - eob[:, None]
    ba2 = ba.reshape(-1, ba.shape[-1])
    bb2 = bb.reshape(-1, bb.shape[-1])
    for w_m, wt_m in zip(om, wt):
        fa = np.sqrt(2.0 * da / (da * da + w_m * w_m)).reshape(-1, 1)
        fb = np.sqrt(2.0 * db / (db * db + w_m * w_m)).reshape(-1, 1)
        pi = (ba2 * fa).T @ (ba2 * fa) + (bb2 * fb).T @ (bb2 * fb)
        ev_pi = np.linalg.eigvalsh(pi)
        drpa_ref += (wt_m / (2.0 * np.pi)) * float(np.sum(np.log1p(ev_pi) - ev_pi))

    # Reference UKS canonical OS + SS RI-MP2
    def reg_fn(d):
        return ((1.0 - np.exp(-kappa * d)) ** 2) / d if kappa > 0.0 else 1.0 / d

    eri_ab = np.einsum("iap,jbp->iajb", ba, bb, optimize=True)
    d_ab = da[:, :, None, None] + db[None, None, :, :]
    os_ref = float(-np.sum(reg_fn(d_ab) * eri_ab * eri_ab))

    eri_aa = np.einsum("iap,jbp->iajb", ba, ba, optimize=True)
    d_aa = da[:, :, None, None] + da[None, None, :, :]
    ss_aa = float(-0.5 * np.sum(reg_fn(d_aa) * eri_aa * (eri_aa - eri_aa.transpose(0, 3, 2, 1))))

    eri_bb = np.einsum("iap,jbp->iajb", bb, bb, optimize=True)
    d_bb = db[:, :, None, None] + db[None, None, :, :]
    ss_bb = float(-0.5 * np.sum(reg_fn(d_bb) * eri_bb * (eri_bb - eri_bb.transpose(0, 3, 2, 1))))
    ss_ref = ss_aa + ss_bb

    fit = DensityFit(mol, aux, omega=omega, lindep=1e-9)
    drpa64, _, _ = fit.ri_drpa_uks(coa, cva, eoa, eva, cob, cvb, eob, evb, om, wt, xring_mode=0, ozaki_slices=0)
    drpa32, _, _ = fit.ri_drpa_uks(coa, cva, eoa, eva, cob, cvb, eob, evb, om, wt, xring_mode=0, ozaki_slices=-1)
    assert abs(drpa64 - drpa_ref) < 1e-11
    assert abs(drpa32 - drpa_ref) < 1e-6

    os64, ss64, _ = fit.ri_drpa_uks(coa, cva, eoa, eva, cob, cvb, eob, evb,
                                    np.array([kappa]), np.array([1.0]), xring_mode=7, ozaki_slices=0)
    os32, ss32, _ = fit.ri_drpa_uks(coa, cva, eoa, eva, cob, cvb, eob, evb,
                                    np.array([kappa]), np.array([1.0]), xring_mode=7, ozaki_slices=-1)
    assert abs(os64 - os_ref) < 1e-11 and abs(ss64 - ss_ref) < 1e-11
    assert abs(os32 - os_ref) < 1e-6 and abs(ss32 - ss_ref) < 1e-6


def test_tenxc_uks_roks_and_closed_shell_parity():
    """Verify UKS/ROKS TenXC end-to-end: RKS parity on H2O, UKS/ROKS/Newton on O2, and 3d-TM FeO+."""
    from pyscf import gto, scf

    # 1. Exact RKS == UKS parity on closed-shell H2O
    h2o = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0)
    kw = dict(
        omega=0.42, a_lr_scf=1.0, a_sr_scf=0.0, a_sr=0.5, sr_x="r2scan", sr_corr="drpa",
        c_sr_scale=0.5, c_sr_os=0.5, c_sr_ss=0.5, sr_mp2_mode="sr_cross", mp2_exact=True,
        corr_orbitals="semicanonical", rse_mode="resum", frozen_core=True, lr_compress=1e-6,
        auxbasis="def2-universal-jkfit", auxbasis_corr="def2-svp-rifit", auto_etb=False,
        grid_level=2, nomega=16, rpa_f32=False,
    )
    tx_r = TenXC(h2o, **kw)
    e_r = tx_r.kernel()
    dm_cs = scf.hf.init_guess_by_minao(h2o)
    tx_u = TenXC(h2o, unrestricted=True, **kw)
    e_u = tx_u.kernel(dm0=(0.5 * dm_cs, 0.5 * dm_cs))
    assert abs(e_u - e_r) < 1e-9
    assert abs(tx_u.e_c_drpa - tx_r.e_c_drpa) < 1e-10
    assert abs(tx_u.e_c_sr_os - tx_r.e_c_sr_os) < 1e-10
    assert abs(tx_u.e_c_sr_ss - tx_r.e_c_sr_ss) < 1e-10
    assert abs(tx_u.s2) < 1e-12

    # 2. Triplet O2: UKS DIIS == UKS Newton, and ROKS exact <S^2> == 2.0
    o2 = gto.M(atom="O 0 0 0; O 0 0 1.2075", basis="def2-svp", spin=2, verbose=0)
    tx_o2_diis = TenXC(o2, scf_solver="diis", **kw)
    e_o2_diis = tx_o2_diis.kernel()
    tx_o2_newt = TenXC(o2, scf_solver="newton", **kw)
    e_o2_newt = tx_o2_newt.kernel()
    assert abs(tx_o2_newt.e_scf - tx_o2_diis.e_scf) < 1e-8
    assert abs(e_o2_newt - e_o2_diis) < 1e-6
    assert abs(tx_o2_diis.s2 - 2.0) < 0.05

    tx_o2_ro = TenXC(o2, restricted_open=True, **kw)
    e_o2_ro = tx_o2_ro.kernel()
    assert tx_o2_ro.converged and np.isfinite(e_o2_ro)
    assert abs(tx_o2_ro.s2 - 2.0) < 1e-12
    assert tx_o2_ro.e_scf >= tx_o2_diis.e_scf - 1e-8
    # Guest-Saunders ROKS must automatically use semicanonical spin-orbitals even if corr_orbitals="scf"
    kw_scf_orb = dict(kw, corr_orbitals="scf")
    tx_o2_ro_scf = TenXC(o2, restricted_open=True, **kw_scf_orb)
    assert abs(tx_o2_ro_scf.kernel() - e_o2_ro) < 1e-10

    # 3. 3d-TM Fe SCF rebel smoke test: FeO+ (sextet, spin=5) with auto warm-start & stability check
    feo = gto.M(atom="Fe 0 0 0; O 0 0 1.64", basis="def2-svp", charge=1, spin=5, verbose=0)
    tx_fe = TenXC(feo, scf_solver="auto", warm_start="auto", stability_check="auto", **kw)
    e_fe = tx_fe.kernel()
    assert tx_fe.converged and np.isfinite(e_fe)
    assert tx_fe.scf_stable is True
    assert tx_fe.s2 >= 8.75 - 1e-6  # S=5/2 => S(S+1) = 8.75

    # 4. Internal stability verification on closed-shell H2O (explicit stability_check=True)
    tx_h2o_st = TenXC(h2o, warm_start="semilocal", stability_check=True, **kw)
    e_h2o_st = tx_h2o_st.kernel()
    assert tx_h2o_st.scf_stable is True
    assert abs(tx_h2o_st.e_scf - tx_r.e_scf) < 1e-8
    assert abs(e_h2o_st - e_r) < 1e-6


@pytest.mark.parametrize("xring_mode,xring_name", [(1, "sosex"), (2, "axk")])
def test_ri_drpa_uks_xring_parity_and_one_electron_exact(xring_mode, xring_name):
    """GPU UKS AC-SOSEX (mode 1) and AXK (mode 2):
    1. Closed-shell UKS matches RKS ri_drpa to < 1e-12 Ha on H2O (omega=0.42).
    2. 1-electron H atom AC-SOSEX cancels dRPA self-correlation to < 1e-12 Ha.
    3. Open-shell OH* UKS matches independent NumPy reference to < 1e-11 Ha.
    4. End-to-end TenXC.v4(..., xring='sosex'|'axk') UKS matches RKS on H2O."""
    from pyscf import df, gto, scf

    # 1. Closed-shell UKS == RKS parity on H2O
    mol_cs = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0)
    mf_cs = scf.RHF(mol_cs).run()
    nocc = mol_cs.nelectron // 2
    co, cv = mf_cs.mo_coeff[:, 1:nocc], mf_cs.mo_coeff[:, nocc:]
    eo, ev = mf_cs.mo_energy[1:nocc], mf_cs.mo_energy[nocc:]
    aux_cs = df.addons.make_auxmol(mol_cs, "def2-svp-rifit")
    fit_cs = DensityFit(mol_cs, aux_cs, omega=0.42, lindep=1e-9)
    om, wt = imaginary_freq_quadrature(16, float(ev[0] - eo[-1]), float(ev[-1] - eo[0]))
    drpa_r, xr_r, _ = fit_cs.ri_drpa(co, cv, eo, ev, om, wt, spin_factor=2.0, xring_mode=xring_mode)
    drpa_u, xr_u, _ = fit_cs.ri_drpa_uks(co, cv, eo, ev, co, cv, eo, ev, om, wt, xring_mode=xring_mode)
    assert abs(drpa_u - drpa_r) < 1e-12
    assert abs(xr_u - xr_r) < 1e-12

    # 2. Exact 1-electron self-correlation cancellation on H atom (nb == 0)
    mol_h = gto.M(atom="H 0 0 0", basis="def2-svp", spin=1, verbose=0)
    mf_h = scf.UHF(mol_h).run()
    coa_h, cva_h = mf_h.mo_coeff[0][:, :1], mf_h.mo_coeff[0][:, 1:]
    eoa_h, eva_h = mf_h.mo_energy[0][:1], mf_h.mo_energy[0][1:]
    aux_h = df.addons.make_auxmol(mol_h, "def2-universal-jkfit")
    fit_h = DensityFit(mol_h, aux_h, omega=0.42, lindep=1e-9)
    om_h, wt_h = imaginary_freq_quadrature(16, float(eva_h[0] - eoa_h[-1]), float(eva_h[-1] - eoa_h[0]))
    drpa_h, xr_h, _ = fit_h.ri_drpa_uks(
        coa_h, cva_h, eoa_h, eva_h,
        np.zeros((mol_h.nao, 0)), np.zeros((mol_h.nao, 0)), np.zeros(0), np.zeros(0),
        om_h, wt_h, xring_mode=xring_mode,
    )
    if xring_mode == 1:
        assert abs(drpa_h + xr_h) < 1e-12, (drpa_h, xr_h)
    else:
        assert xr_h > 0.0 and abs(drpa_h + xr_h) < abs(drpa_h) * 0.2

    # 3. Open-shell OH* UKS vs independent NumPy reference
    mol = gto.M(atom="O 0 0 0; H 0 0 0.97", basis="def2-svp", spin=1, verbose=0)
    mf = scf.UHF(mol).run()
    na, nb = mol.nelec
    coa, cva = mf.mo_coeff[0][:, 1:na], mf.mo_coeff[0][:, na:]
    cob, cvb = mf.mo_coeff[1][:, 1:nb], mf.mo_coeff[1][:, nb:]
    eoa, eva = mf.mo_energy[0][1:na], mf.mo_energy[0][na:]
    eob, evb = mf.mo_energy[1][1:nb], mf.mo_energy[1][nb:]
    aux = df.addons.make_auxmol(mol, "def2-svp-rifit")
    fit = DensityFit(mol, aux, omega=0.42, lindep=1e-9)
    ba = fit.mo_tensor(coa, cva)  # (noa, nva, naux)
    bb = fit.mo_tensor(cob, cvb)  # (nob, nvb, naux)
    dmin = min(float(eva[0] - eoa[-1]), float(evb[0] - eob[-1]))
    dmax = max(float(eva[-1] - eoa[0]), float(evb[-1] - eob[0]))
    om_o, wt_o = imaginary_freq_quadrature(16, dmin, dmax)
    da = eva[None, :] - eoa[:, None]
    db = evb[None, :] - eob[:, None]
    ba2 = ba.reshape(-1, ba.shape[-1])
    bb2 = bb.reshape(-1, bb.shape[-1])
    xr_ref = 0.0
    for w_m, wt_m in zip(om_o, wt_o):
        fa = 2.0 * da / (da * da + w_m * w_m)
        fb = 2.0 * db / (db * db + w_m * w_m)
        pi = (ba2 * np.sqrt(fa).reshape(-1, 1)).T @ (ba2 * np.sqrt(fa).reshape(-1, 1))
        pi += (bb2 * np.sqrt(fb).reshape(-1, 1)).T @ (bb2 * np.sqrt(fb).reshape(-1, 1))
        q, u = np.linalg.eigh(pi)
        q = np.maximum(q, 0.0)
        if xring_mode == 1:
            mq = np.where(q < 1e-4, 0.5 - q / 3.0 + 0.25 * q * q - 0.2 * q ** 3, (q - np.log1p(q)) / np.where(q > 0, q * q, 1.0))
        else:
            mq = np.where(q < 1e-4, 0.5 - (2.0 / 3.0) * q + 0.75 * q * q - 0.8 * q ** 3, (np.log1p(q) - q / (1.0 + q)) / np.where(q > 0, q * q, 1.0))
        mmat = (u * mq[None, :]) @ u.T
        for b_s, f_s in [(ba, fa), (bb, fb)]:
            # sum_{ijab} f_ia f_jb (ib|ja) [B_ia^T M B_jb]
            g_bare = np.einsum("ibp,jap->iajb", b_s, b_s, optimize=True)
            bm = np.einsum("iap,pq->iaq", b_s, mmat, optimize=True)
            g_scr = np.einsum("iaq,jbq->iajb", bm, b_s, optimize=True)
            xr_ref += (wt_m / (2.0 * np.pi)) * float(np.einsum("ia,jb,iajb,iajb->", f_s, f_s, g_bare, g_scr, optimize=True))
    _, xr_gpu, _ = fit.ri_drpa_uks(coa, cva, eoa, eva, cob, cvb, eob, evb, om_o, wt_o, xring_mode=xring_mode)
    assert abs(xr_gpu - xr_ref) < 1e-11, (xring_name, xr_gpu, xr_ref)

    # 4. End-to-end TenXC.v4 UKS == RKS with xring
    tx_r = TenXC.v4(mol_cs, xring=xring_name, grid_level=2, conv_tol=1e-11, single_switch=None, rpa_f32=False)
    e_r = tx_r.kernel()
    tx_u = TenXC.v4(mol_cs, xring=xring_name, unrestricted=True, grid_level=2, conv_tol=1e-11, single_switch=None, rpa_f32=False)
    dm_cs = scf.hf.init_guess_by_minao(mol_cs)
    e_u = tx_u.kernel(dm0=(0.5 * dm_cs, 0.5 * dm_cs))
    assert abs(tx_u.e_c_xring - tx_r.e_c_xring) < 1e-10
    assert abs(e_u - e_r) < 1e-9
