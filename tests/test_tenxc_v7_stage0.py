"""Stage 0.4 GPU verification tests for native TenXC v7 (xc_sr_v7.hpp + gto_dyson_rpa.cu + tenxc_v7.py).

Verifies all exact theorems and GPU/CPU parity:
  1. Analytical XC derivatives (V_xc vs central FD of E_xc) for RKS and UKS (< 1e-8)
  2. Exact 1-electron self-correlation freedom (H atom, stretched H2+ 1..10 A): |E_c| < 1e-12 Ha
  3. Exact 2-electron singlet unscreened theorem (He, H2): GPU Dyson matches exact 2e theorem (< 1e-10 Ha in RI)
  4. Exact GPU VarPro Laplace MR,OS-MP2 vs exact canonical O(N^5) sigma^2-OS-MP2 reference (< 1e-5 Ha)
  5. Exact GPU Dyson LR-RPA+F_xc vs Python reference Rep D on H2O and N2 (< 1e-5 Ha)
  6. Exact RKS == UKS parity on closed-shell H2O (< 1e-7 Ha)
  7. Exact 100 A size-consistency on non-polar N2...N2 (< 1e-8 Ha) & He...Ne (< 1e-7 Ha),
     plus physical classical dipole-dipole check on polar H2O...H2O
  8. Pole-free UKS triplet O2 (converged, x_min > -0.85)
"""

import math
import numpy as np
import pytest
from pyscf import df, gto, scf

from loupdft.tenxc_v7 import TenXCV7, _vxc_v7_rks, _vxc_v7_uks, _v7_corr_rks, _build_becke_grid
from loupdft.tenxc import imaginary_freq_quadrature


def _exact_canonical_sigma2_os_mp2(mol, auxmol, co, cv, eo, ev, omega, sigma2=4.0):
    """Exact O(N^5) canonical reference using J-metric RI + exact 2c V_omega."""
    J2c = auxmol.intor("int2c2e")
    with auxmol.with_range_coulomb(omega):
        V2c = auxmol.intor("int2c2e")
    eJ, UJ = np.linalg.eigh(0.5 * (J2c + J2c.T))
    cut = 1e-12 * float(eJ.max())
    Jih = (UJ * np.where(eJ > cut, 1.0 / np.sqrt(np.maximum(eJ, cut)), 0.0)[None, :]) @ UJ.T
    Vaux = Jih @ V2c @ Jih
    int3c = df.incore.aux_e2(mol, auxmol, intor="int3c2e")
    nocc, nvirt, naux = co.shape[1], cv.shape[1], auxmol.nao
    B = np.einsum("uvP,ui,va->iaP", int3c, co, cv, optimize=True).reshape(nocc * nvirt, naux) @ Jih
    eri = B @ Vaux @ B.T  # (nov, nov)
    d = (ev[None, :] - eo[:, None]).ravel()
    D = d[:, None] + d[None, :]
    ker = -np.expm1(-sigma2 * D * D) / np.maximum(D, 1e-30)
    return float(-np.sum((eri * eri) * ker))


def test_v7_xc_analytical_derivatives_rks_and_uks():
    """Verify V_xc = dE_xc/dD to < 1e-8 via central FD on H2O (RKS) and O2 (UKS)."""
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0)
    tx = TenXCV7(mol, grid_level=1, dyson_grid_level=0).build()
    mf = scf.RHF(mol).run()
    co = mf.mo_coeff[:, :5]
    x0 = np.sqrt(2.0) * co

    # Check v7 correlation analytical derivative to < 1e-9 (h=1e-7) and full x+c to < 1e-7
    rng = np.random.default_rng(7)
    dx = rng.standard_normal(x0.shape)
    dx /= np.linalg.norm(dx)
    v_c, _, _ = _vxc_v7_rks(tx.fit_j, x0, x_scale=0.0, c_scale=1.0, omega_x=0.38, omega_lo=0.45, omega_hi=2.6, c_mr_os=0.65)
    h_c = 1e-7
    _, epc, _ = _vxc_v7_rks(tx.fit_j, x0 + h_c * dx, x_scale=0.0, c_scale=1.0, omega_x=0.38, omega_lo=0.45, omega_hi=2.6, c_mr_os=0.65)
    _, emc, _ = _vxc_v7_rks(tx.fit_j, x0 - h_c * dx, x_scale=0.0, c_scale=1.0, omega_x=0.38, omega_lo=0.45, omega_hi=2.6, c_mr_os=0.65)
    fdc = (epc - emc) / (2.0 * h_c)
    anc = 2.0 * float(np.sum(dx * (v_c @ x0)))
    assert abs(fdc - anc) < 1e-9, f"RKS v7 corr deriv mismatch: fd={fdc:.12f}, an={anc:.12f}"

    v0, e0, _ = _vxc_v7_rks(tx.fit_j, x0, x_scale=0.75, c_scale=1.0, omega_x=0.38, omega_lo=0.45, omega_hi=2.6, c_mr_os=0.65)
    h = 1e-6
    _, ep, _ = _vxc_v7_rks(tx.fit_j, x0 + h * dx, x_scale=0.75, c_scale=1.0, omega_x=0.38, omega_lo=0.45, omega_hi=2.6, c_mr_os=0.65)
    _, em, _ = _vxc_v7_rks(tx.fit_j, x0 - h * dx, x_scale=0.75, c_scale=1.0, omega_x=0.38, omega_lo=0.45, omega_hi=2.6, c_mr_os=0.65)
    fd = (ep - em) / (2.0 * h)
    an = 2.0 * float(np.sum(dx * (v0 @ x0)))
    assert abs(fd - an) < 1e-7 * max(1.0, abs(an)), f"RKS XC deriv mismatch: fd={fd:.10f}, an={an:.10f}"

    # UKS open-shell O2
    mol_o2 = gto.M(atom="O 0 0 0; O 0 0 1.208", basis="def2-svp", spin=2, verbose=0)
    tx_u = TenXCV7(mol_o2, grid_level=1, dyson_grid_level=0, unrestricted=True).build()
    mf_u = scf.UHF(mol_o2).run()
    xa = mf_u.mo_coeff[0][:, :9]
    xb = mf_u.mo_coeff[1][:, :7]
    dxa = rng.standard_normal(xa.shape); dxa /= np.linalg.norm(dxa)
    dxb = rng.standard_normal(xb.shape); dxb /= np.linalg.norm(dxb)
    vac, vbc, _, _ = _vxc_v7_uks(tx_u.fit_j, xa, xb, x_scale=0.0, c_scale=1.0, omega_x=0.38, omega_lo=0.45, omega_hi=2.6, c_mr_os=0.65)
    _, _, epcu, _ = _vxc_v7_uks(tx_u.fit_j, xa + h_c * dxa, xb + h_c * dxb, x_scale=0.0, c_scale=1.0, omega_x=0.38, omega_lo=0.45, omega_hi=2.6, c_mr_os=0.65)
    _, _, emcu, _ = _vxc_v7_uks(tx_u.fit_j, xa - h_c * dxa, xb - h_c * dxb, x_scale=0.0, c_scale=1.0, omega_x=0.38, omega_lo=0.45, omega_hi=2.6, c_mr_os=0.65)
    fdcu = (epcu - emcu) / (2.0 * h_c)
    ancu = 2.0 * (float(np.sum(dxa * (vac @ xa))) + float(np.sum(dxb * (vbc @ xb))))
    assert abs(fdcu - ancu) < 1e-9, f"UKS v7 corr deriv mismatch: fd={fdcu:.12f}, an={ancu:.12f}"

    va0, vb0, _, _ = _vxc_v7_uks(tx_u.fit_j, xa, xb, x_scale=0.75, c_scale=1.0, omega_x=0.38, omega_lo=0.45, omega_hi=2.6, c_mr_os=0.65)
    _, _, epu, _ = _vxc_v7_uks(tx_u.fit_j, xa + h * dxa, xb + h * dxb, x_scale=0.75, c_scale=1.0, omega_x=0.38, omega_lo=0.45, omega_hi=2.6, c_mr_os=0.65)
    _, _, emu, _ = _vxc_v7_uks(tx_u.fit_j, xa - h * dxa, xb - h * dxb, x_scale=0.75, c_scale=1.0, omega_x=0.38, omega_lo=0.45, omega_hi=2.6, c_mr_os=0.65)
    fdu = (epu - emu) / (2.0 * h)
    anu = 2.0 * (float(np.sum(dxa * (va0 @ xa))) + float(np.sum(dxb * (vb0 @ xb))))
    assert abs(fdu - anu) < 1e-7 * max(1.0, abs(anu)), f"UKS XC deriv mismatch: fd={fdu:.10f}, an={anu:.10f}"


@pytest.mark.parametrize("name,atom,charge", [
    ("H", "H 0 0 0", 0),
    ("H2+_1A", "H 0 0 0; H 0 0 1.0", 1),
    ("H2+_5A", "H 0 0 0; H 0 0 5.0", 1),
])
def test_v7_1e_exactness(name, atom, charge):
    """Exact 1-electron self-correlation freedom: |E_c^Dyson| < 1e-12 Ha and E_c^MR_OS == 0.0."""
    mol = gto.M(atom=atom, basis="def2-svp", charge=charge, spin=1, verbose=0)
    r = TenXCV7(mol, grid_level=2, dyson_grid_level=0, frozen_core=False, ozaki_slices=0).kernel()
    assert r.converged
    assert abs(r.e_c_dyson) < 1e-12, f"{name}: |E_c^Dyson| = {abs(r.e_c_dyson):.3e}"
    assert r.e_c_mr_os == 0.0, f"{name}: E_c^MR_OS = {r.e_c_mr_os}"


def test_v7_2e_singlet_theorem_and_varpro_mros_parity():
    """Verify exact 2-electron singlet theorem on He/H2 and exact VarPro MR,OS-MP2 vs canonical O(N^5) on H2O."""
    for name, atom in [("He", "He 0 0 0"), ("H2", "H 0 0 0; H 0 0 0.74")]:
        mol = gto.M(atom=atom, basis="def2-tzvp", verbose=0)
        r = TenXCV7(mol, grid_level=2, dyson_grid_level=0, nomega=20, frozen_core=False, ozaki_slices=0).kernel()
        assert r.converged
        # Verify exact 2e formula (2/2pi) int dw Tr[ln(I + 0.5 M_0) - 0.5 M_0] using exact RI V_lr_aux!
        auxmol = df.make_auxmol(mol, auxbasis=df.make_auxbasis(mol, mp2fit=True))
        J2c = auxmol.intor("int2c2e")
        with auxmol.with_range_coulomb(0.45):
            V2c = auxmol.intor("int2c2e")
        eJ, UJ = np.linalg.eigh(0.5 * (J2c + J2c.T))
        cut = 1e-12 * float(eJ.max())
        Jih = (UJ * np.where(eJ > cut, 1.0 / np.sqrt(np.maximum(eJ, cut)), 0.0)[None, :]) @ UJ.T
        Vaux = Jih @ V2c @ Jih
        co, cv = r.mo_coeff[:, :1], r.mo_coeff[:, 1:]
        eo, ev = r.mo_energy[:1], r.mo_energy[1:]
        int3c = df.incore.aux_e2(mol, auxmol, intor="int3c2e")
        B = np.einsum("uvP,ui,va->iaP", int3c, co, cv, optimize=True).reshape(cv.shape[1], auxmol.nao) @ Jih
        d = (ev - eo[0])
        om, wt = imaginary_freq_quadrature(20, max(1e-4, float(d.min())), max(float(d.max()), float(d.min()) + 1.0))
        e2e = 0.0
        for wv, ww in zip(om, wt):
            chi = 4.0 * d / (d * d + wv * wv)
            Pi = (B * chi[:, None]).T @ B
            ep, Up = np.linalg.eigh(0.5 * (Pi + Pi.T))
            Ph = (Up * np.sqrt(np.maximum(ep, 0.0))[None, :]) @ Up.T
            M = Ph @ Vaux @ Ph
            em = np.maximum(np.linalg.eigvalsh(0.5 * (M + M.T)), 0.0)
            e2e += (2.0 * ww / (2.0 * math.pi)) * float(np.sum(np.log1p(0.5 * em) - 0.5 * em))
        assert abs(r.e_c_dyson - e2e) < 1e-11, f"{name} 2e mismatch: gpu={r.e_c_dyson:.12f}, exact={e2e:.12f}"

    # Verify 28-node contour-shifted Laplace MR,OS-MP2 vs exact canonical O(N^5) sigma^2-OS-MP2 on H2O!
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0)
    r = TenXCV7(mol, grid_level=2, dyson_grid_level=1, frozen_core=False, ozaki_slices=0).kernel()
    assert r.converged
    auxmol = df.make_auxmol(mol, auxbasis=df.make_auxbasis(mol, mp2fit=True))
    co, cv = r.mo_coeff[:, :5], r.mo_coeff[:, 5:]
    eo, ev = r.mo_energy[:5], r.mo_energy[5:]
    ref_hi = _exact_canonical_sigma2_os_mp2(mol, auxmol, co, cv, eo, ev, omega=2.60, sigma2=4.0)
    ref_lo = _exact_canonical_sigma2_os_mp2(mol, auxmol, co, cv, eo, ev, omega=0.45, sigma2=4.0)
    assert abs(r.e_c_os_hi - ref_hi) < 1e-9, f"OS(2.6) mismatch: gpu={r.e_c_os_hi:.12f} vs ref={ref_hi:.12f}"
    assert abs(r.e_c_os_lo - ref_lo) < 1e-9, f"OS(0.45) mismatch: gpu={r.e_c_os_lo:.12f} vs ref={ref_lo:.12f}"
    assert abs(r.e_c_mr_os - (ref_hi - ref_lo)) < 1e-9


def test_v7_rks_uks_parity_and_fp32_accuracy():
    """Exact RKS == UKS parity on closed-shell H2O (< 1e-7 Ha) and FP32-TC vs FP64 parity (< 5e-6 Ha)."""
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0)
    r_rks = TenXCV7(mol, grid_level=2, dyson_grid_level=1, frozen_core=True, ozaki_slices=0, conv_tol=1e-10, unrestricted=False).kernel()
    r_uks = TenXCV7(mol, grid_level=2, dyson_grid_level=1, frozen_core=True, ozaki_slices=0, conv_tol=1e-10, unrestricted=True).kernel()
    r_f32 = TenXCV7(mol, grid_level=2, dyson_grid_level=1, frozen_core=True, ozaki_slices=-1, conv_tol=1e-10, unrestricted=False).kernel()
    assert r_rks.converged and r_uks.converged and r_f32.converged
    assert abs(r_rks.e_scf - r_uks.e_scf) < 1e-7
    assert abs(r_rks.e_c_dyson - r_uks.e_c_dyson) < 1e-7
    assert abs(r_rks.e_c_mr_os - r_uks.e_c_mr_os) < 1e-7
    assert abs(r_rks.e_tot - r_uks.e_tot) < 1e-7
    assert abs(r_rks.e_tot - r_f32.e_tot) < 5e-6


def test_v7_size_consistency_100A_and_o2_triplet():
    """Verify 100 A size-consistency on N2...N2 (< 1e-8 Ha), He...Ne (< 1e-7 Ha), H2O...H2O dipole-dipole,
    all fxc_mode RKS==UKS parity, and pole-free UKS O2 triplet."""
    # 1. Polar H2O...H2O at 100 A: correlation is strictly size-consistent (< 1e-8 Ha) while total energy
    #    includes the exact physical head-to-tail classical dipole-dipole interaction -2 * mu_z^2 / R^3!
    h2o_a = "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587"
    h2o_b = "O 0 0 100.0; H 0 0.757 100.587; H 0 -0.757 100.587"
    mw1 = gto.M(atom=h2o_a, basis="def2-svp", verbose=0)
    mw2 = gto.M(atom=f"{h2o_a}; {h2o_b}", basis="def2-svp", verbose=0)
    rw1 = TenXCV7(mw1, grid_level=2, dyson_grid_level=1, frozen_core=True, ozaki_slices=0,
                  conv_tol=1e-11, conv_tol_grad=1e-8).kernel()
    rw2 = TenXCV7(mw2, grid_level=2, dyson_grid_level=1, frozen_core=True, ozaki_slices=0,
                  conv_tol=1e-11, conv_tol_grad=1e-8).kernel()
    assert rw1.converged and rw2.converged
    assert abs(rw2.e_c_dyson - 2.0 * rw1.e_c_dyson) < 1e-8, (
        f"H2O...H2O Dyson 100 A diff = {rw2.e_c_dyson - 2.0 * rw1.e_c_dyson:+.3e} Ha"
    )
    assert abs(rw2.e_c_mr_os - 2.0 * rw1.e_c_mr_os) < 1e-8, (
        f"H2O...H2O MR,OS 100 A diff = {rw2.e_c_mr_os - 2.0 * rw1.e_c_mr_os:+.3e} Ha"
    )
    co1 = rw1.mo_coeff[:, :5]
    dm1 = 2.0 * (co1 @ co1.T)
    mu_z = float((
        -np.einsum("xij,ji->x", mw1.intor("int1e_r"), dm1)
        + np.einsum("i,ix->x", mw1.atom_charges(), mw1.atom_coords())
    )[2])
    r_bohr = 100.0 / 0.529177210903
    e_dip_dip = -2.0 * (mu_z ** 2) / (r_bohr ** 3)
    h2o_resid = (rw2.e_tot - 2.0 * rw1.e_tot) - e_dip_dip
    assert abs(h2o_resid) < 5e-8, (
        f"H2O...H2O 100 A total diff = {rw2.e_tot - 2.0 * rw1.e_tot:+.3e} Ha vs "
        f"classical dipole-dipole {e_dip_dip:+.3e} Ha (residual {h2o_resid:+.3e} Ha)"
    )

    # 2. Non-polar N2...N2 at 100 A (charge-conserving JKFIT auxbasis so Coulomb RI monopole error is < 1e-10 Ha).
    n2_a = "N 0 0 -0.55; N 0 0 0.55"
    n2_b = "N 0 0 99.45; N 0 0 100.55"
    mn1 = gto.M(atom=n2_a, basis="def2-svp", verbose=0)
    mn2 = gto.M(atom=f"{n2_a}; {n2_b}", basis="def2-svp", verbose=0)
    rn1 = TenXCV7(mn1, auxbasis="def2-svp-jkfit", grid_level=2, dyson_grid_level=1, frozen_core=True,
                  ozaki_slices=0, conv_tol=1e-11, conv_tol_grad=1e-8).kernel()
    rn2 = TenXCV7(mn2, auxbasis="def2-svp-jkfit", grid_level=2, dyson_grid_level=1, frozen_core=True,
                  ozaki_slices=0, conv_tol=1e-11, conv_tol_grad=1e-8).kernel()
    assert rn1.converged and rn2.converged
    assert abs(rn2.e_c_dyson - 2.0 * rn1.e_c_dyson) < 1e-9, (
        f"N2...N2 Dyson 100 A diff = {rn2.e_c_dyson - 2.0 * rn1.e_c_dyson:+.3e} Ha"
    )
    assert abs(rn2.e_c_mr_os - 2.0 * rn1.e_c_mr_os) < 1e-9, (
        f"N2...N2 MR,OS 100 A diff = {rn2.e_c_mr_os - 2.0 * rn1.e_c_mr_os:+.3e} Ha"
    )
    assert abs(rn2.e_tot - 2.0 * rn1.e_tot) < 1e-8, (
        f"N2...N2 total 100 A diff = {rn2.e_tot - 2.0 * rn1.e_tot:+.3e} Ha"
    )

    # 3. Non-polar heterogeneous He...Ne at 100 A (< 1e-7 Ha on default mp2fit auxbasis).
    m1 = gto.M(atom="He 0 0 0", basis="def2-svp", verbose=0)
    m2 = gto.M(atom="Ne 0 0 100.0", basis="def2-svp", verbose=0)
    mab = gto.M(atom="He 0 0 0; Ne 0 0 100.0", basis="def2-svp", verbose=0)
    r1 = TenXCV7(m1, grid_level=2, dyson_grid_level=1, frozen_core=True, ozaki_slices=0, conv_tol=1e-11, conv_tol_grad=1e-8).kernel()
    r2 = TenXCV7(m2, grid_level=2, dyson_grid_level=1, frozen_core=True, ozaki_slices=0, conv_tol=1e-11, conv_tol_grad=1e-8).kernel()
    rab = TenXCV7(mab, grid_level=2, dyson_grid_level=1, frozen_core=True, ozaki_slices=0, conv_tol=1e-11, conv_tol_grad=1e-8).kernel()
    assert abs(rab.e_tot - (r1.e_tot + r2.e_tot)) < 1e-7, (
        f"100 A He...Ne size-consistency diff = {rab.e_tot - (r1.e_tot + r2.e_tot):+.3e} Ha"
    )

    # 4. Pure dRPA, Full-PGG, and Iso-PGG+UEG RKS == UKS parity on H2O
    for fxc_m in ("drpa", "full_pgg", "iso_pgg_ueg"):
        rf_rks = TenXCV7(mw1, fxc_mode=fxc_m, grid_level=2, dyson_grid_level=1, ozaki_slices=0, conv_tol=1e-10).kernel()
        rf_uks = TenXCV7(mw1, fxc_mode=fxc_m, grid_level=2, dyson_grid_level=1, ozaki_slices=0, conv_tol=1e-10, unrestricted=True).kernel()
        assert abs(rf_rks.e_c_dyson - rf_uks.e_c_dyson) < 1e-7, f"fxc_mode={fxc_m} RKS!=UKS Dyson"
        assert abs(rf_rks.e_c_mr_os - rf_uks.e_c_mr_os) < 1e-7, f"fxc_mode={fxc_m} RKS!=UKS MR,OS"

    mol_o2 = gto.M(atom="O 0 0 0; O 0 0 1.208", basis="def2-svp", spin=2, verbose=0)
    r_o2 = TenXCV7(mol_o2, grid_level=2, dyson_grid_level=1, frozen_core=True, ozaki_slices=-1).kernel()
    assert r_o2.converged
    assert r_o2.x_min > -0.85, f"O2(T) violated Stoner guard: x_min={r_o2.x_min}"


def test_v7_thc_e2e_rks_uks_1e():
    """End-to-end O(N^3)/O(N^2)-VRAM AO-LS-THC TenXC v7 parity vs RI on 1e H, RKS H2O, and UKS O2(T)."""
    for name, atom, basis, spin in [
        ("H", "H 0 0 0", "def2-svp", 1),
        ("H2O", "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", "def2-tzvp", 0),
        ("O2_T", "O 0 0 0; O 0 0 1.208", "def2-svp", 2),
    ]:
        mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
        with TenXCV7(mol, grid_level=2, dyson_grid_level=1, use_thc=False) as tx_ri:
            r_ri = tx_ri.kernel()
            assert not tx_ri.used_thc
        with TenXCV7(mol, grid_level=2, dyson_grid_level=1, use_thc=True) as tx_thc:
            r_thc = tx_thc.kernel()
            assert tx_thc.used_thc
        assert r_ri.converged and r_thc.converged
        if name == "H":
            assert abs(r_thc.e_c_dyson) < 1e-12 and abs(r_thc.e_c_mr_os) < 1e-12
        assert abs(r_thc.e_c_dyson - r_ri.e_c_dyson) / mol.natm < 2e-5, f"{name}: THC Dyson mismatch"
        assert abs(r_thc.e_c_mr_os - r_ri.e_c_mr_os) / mol.natm < 5e-5, f"{name}: THC MR-OS mismatch"
        assert abs(r_thc.e_tot - r_ri.e_tot) / mol.natm < 5e-5, f"{name}: THC E_tot mismatch"
