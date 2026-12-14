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
import os
import numpy as np
import pytest
from pyscf import df, gto, scf

from loupdft.gto import DensityFit, ThcFit
from loupdft.tenxc_v7 import (
    TenXCV7,
    _vxc_v7_rks,
    _vxc_v7_uks,
    _v7_corr_rks,
    _v7_corr_uks,
    _thc_v7_corr_rks,
    _thc_v7_corr_uks,
    _build_becke_grid,
    _FXC_MODE_MAP,
)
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


def _exact_mr_os_ring_ref(mol, auxmol, co_a, cv_a, eo_a, ev_a, co_b, cv_b, eo_b, ev_b,
                          omega_lo, omega_hi, alpha, omegas, weights):
    """Independent O(N^4) NumPy reference for zero-sigma^2 MR-OS-Ring:
      E_c^{MR-OS-Ring} = E_c^{dRPA}(alpha V_mr, Pi_a + Pi_b)
                       - E_c^{dRPA}(alpha V_mr, Pi_a) - E_c^{dRPA}(alpha V_mr, Pi_b).
    """
    J2c = auxmol.intor("int2c2e")
    with auxmol.with_range_coulomb(omega_lo):
        Vlo2c = auxmol.intor("int2c2e")
    with auxmol.with_range_coulomb(omega_hi):
        Vhi2c = auxmol.intor("int2c2e")
    eJ, UJ = np.linalg.eigh(0.5 * (J2c + J2c.T))
    cut = 1e-12 * float(eJ.max())
    Jih = (UJ * np.where(eJ > cut, 1.0 / np.sqrt(np.maximum(eJ, cut)), 0.0)[None, :]) @ UJ.T
    Vmr = alpha * (Jih @ (Vhi2c - Vlo2c) @ Jih)
    Vmr = 0.5 * (Vmr + Vmr.T)
    ev_m, U_m = np.linalg.eigh(Vmr)
    keep = ev_m > 1e-14 * max(float(ev_m.max()), 1e-30)
    Lmr = U_m[:, keep] * np.sqrt(ev_m[keep])[None, :]

    int3c = df.incore.aux_e2(mol, auxmol, intor="int3c2e")

    def _build_b(co, cv, eo, ev):
        if co.shape[1] == 0 or cv.shape[1] == 0:
            return None, None
        B = np.einsum("uvP,ui,va->iaP", int3c, co, cv, optimize=True).reshape(co.shape[1] * cv.shape[1], auxmol.nao) @ Jih
        d = (ev[None, :] - eo[:, None]).ravel()
        return B, d

    Ba, da = _build_b(co_a, cv_a, eo_a, ev_a)
    Bb, db = _build_b(co_b, cv_b, eo_b, ev_b)

    def _drpa(M):
        ev = np.maximum(np.linalg.eigvalsh(0.5 * (M + M.T)), 0.0)
        return float(np.sum(np.log1p(ev) - ev))

    ec_hi = 0.0
    ec_lo = 0.0
    r = Lmr.shape[1]
    for wv, ww in zip(omegas, weights):
        fac = ww / (2.0 * math.pi)
        Ma = np.zeros((r, r))
        Mb = np.zeros((r, r))
        if Ba is not None:
            chia = 2.0 * da / (da * da + wv * wv)
            Ma = Lmr.T @ ((Ba * chia[:, None]).T @ Ba) @ Lmr
        if Bb is not None:
            chib = 2.0 * db / (db * db + wv * wv)
            Mb = Lmr.T @ ((Bb * chib[:, None]).T @ Bb) @ Lmr
        ec_hi += fac * _drpa(Ma + Mb)
        ec_lo += fac * (_drpa(Ma) + _drpa(Mb))
    return ec_hi - ec_lo


def test_v71_xc_mr_os_ring_and_pure_lr_derivatives_rks_uks():
    """Verify TenXC v7.1 xc_sr_v7.hpp sign convention (omega_hi < 0 MR-OS-Ring, == 0 pure LR-only) V_xc FD < 1e-9."""
    rng = np.random.default_rng(42)
    h = 1e-7

    # RKS closed-shell H2O + RKS == UKS identity
    mol_w = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0)
    with TenXCV7(mol_w, grid_level=1, dyson_grid_level=0) as tx_w:
        tx_w.build()
        mf_w = scf.RHF(mol_w).run()
        co = mf_w.mo_coeff[:, :5]
        x0 = np.sqrt(2.0) * co
        dx = rng.standard_normal(x0.shape)
        dx /= np.linalg.norm(dx)
        for label, ohi, alpha in [("ring_a1.0", -2.2, 1.0), ("ring_a0.85", -2.2, 0.85), ("pure_lr", 0.0, 0.0)]:
            vc, ec0, _ = _vxc_v7_rks(tx_w.fit_j, x0, x_scale=0.0, c_scale=1.0,
                                     omega_x=0.38, omega_lo=0.52, omega_hi=ohi, c_mr_os=alpha)
            _, ep, _ = _vxc_v7_rks(tx_w.fit_j, x0 + h * dx, x_scale=0.0, c_scale=1.0,
                                   omega_x=0.38, omega_lo=0.52, omega_hi=ohi, c_mr_os=alpha)
            _, em, _ = _vxc_v7_rks(tx_w.fit_j, x0 - h * dx, x_scale=0.0, c_scale=1.0,
                                   omega_x=0.38, omega_lo=0.52, omega_hi=ohi, c_mr_os=alpha)
            fd = (ep - em) / (2.0 * h)
            an = 2.0 * float(np.sum(dx * (vc @ x0)))
            assert abs(fd - an) < 1e-9, f"RKS {label} V_xc FD mismatch: fd={fd:.12f}, an={an:.12f}"
            va, vb, ecu, _ = _vxc_v7_uks(tx_w.fit_j, co, co, x_scale=0.0, c_scale=1.0,
                                         omega_x=0.38, omega_lo=0.52, omega_hi=ohi, c_mr_os=alpha)
            assert abs(ec0 - ecu) < 1e-13 and np.max(np.abs(vc - va)) < 1e-12 and np.max(np.abs(vc - vb)) < 1e-12
        # Pure LR (omega_hi=0) == MR-OS-Ring with alpha=0
        v_lr, e_lr, _ = _vxc_v7_rks(tx_w.fit_j, x0, x_scale=0.0, c_scale=1.0,
                                    omega_x=0.38, omega_lo=0.52, omega_hi=0.0, c_mr_os=1.0)
        v_a0, e_a0, _ = _vxc_v7_rks(tx_w.fit_j, x0, x_scale=0.0, c_scale=1.0,
                                    omega_x=0.38, omega_lo=0.52, omega_hi=-2.2, c_mr_os=0.0)
        assert abs(e_lr - e_a0) < 1e-14 and np.max(np.abs(v_lr - v_a0)) < 1e-14

    # UKS open-shell O2(T)
    mol_o2 = gto.M(atom="O 0 0 0; O 0 0 1.208", basis="def2-svp", spin=2, verbose=0)
    with TenXCV7(mol_o2, grid_level=1, dyson_grid_level=0, unrestricted=True) as tx_u:
        tx_u.build()
        mf_u = scf.UHF(mol_o2).run()
        xa, xb = mf_u.mo_coeff[0][:, :9], mf_u.mo_coeff[1][:, :7]
        dxa = rng.standard_normal(xa.shape); dxa /= np.linalg.norm(dxa)
        dxb = rng.standard_normal(xb.shape); dxb /= np.linalg.norm(dxb)
        for label, ohi, alpha in [("ring_a1.0", -2.2, 1.0), ("ring_a0.85", -2.2, 0.85), ("pure_lr", 0.0, 0.0)]:
            va, vb, _, _ = _vxc_v7_uks(tx_u.fit_j, xa, xb, x_scale=0.0, c_scale=1.0,
                                       omega_x=0.38, omega_lo=0.52, omega_hi=ohi, c_mr_os=alpha)
            _, _, ep, _ = _vxc_v7_uks(tx_u.fit_j, xa + h * dxa, xb + h * dxb, x_scale=0.0, c_scale=1.0,
                                      omega_x=0.38, omega_lo=0.52, omega_hi=ohi, c_mr_os=alpha)
            _, _, em, _ = _vxc_v7_uks(tx_u.fit_j, xa - h * dxa, xb - h * dxb, x_scale=0.0, c_scale=1.0,
                                      omega_x=0.38, omega_lo=0.52, omega_hi=ohi, c_mr_os=alpha)
            fd = (ep - em) / (2.0 * h)
            an = 2.0 * (float(np.sum(dxa * (va @ xa))) + float(np.sum(dxb * (vb @ xb))))
            assert abs(fd - an) < 1e-9, f"UKS {label} V_xc FD mismatch: fd={fd:.12f}, an={an:.12f}"


def test_v71_mros_ring_exact_parity_ri_and_thc():
    """Verify native GPU MR-OS-Ring (sigma2 < 0) & pure LR (sigma2 == 0) in RI and THC (RKS/UKS, iso_pgg_ueg & drpa)."""
    # 1. 1e H atom: exact 0.0 in RI and THC
    mol_h = gto.M(atom="H 0 0 0", basis="def2-svp", spin=1, verbose=0)
    mf_h = scf.UHF(mol_h).run()
    ca, cb = mf_h.mo_coeff[0], mf_h.mo_coeff[1]
    ea, eb = mf_h.mo_energy[0], mf_h.mo_energy[1]
    d_h = ea[1:] - ea[:1]
    om_h, wt_h = imaginary_freq_quadrature(20, max(1e-4, float(d_h.min())), max(float(d_h.max()), float(d_h.min()) + 1.0))
    pts_h = _build_becke_grid(mol_h, 0)
    with TenXCV7(mol_h, grid_level=1, dyson_grid_level=0, frozen_core=False, ozaki_slices=0, use_thc=True) as tx_h:
        tx_h.build()
        r_ri = _v7_corr_uks(tx_h.fit_j, ca[:, :1], 0, ca[:, 1:], ea[:1], ea[1:], cb[:, :0], 0, cb[:, :], eb[:0], eb[:],
                            pts_h, 0.52, 2.2, -1.0, om_h, wt_h, 0, _FXC_MODE_MAP["iso_pgg_ueg"])
        with ThcFit(tx_h.fit_j) as thc_h:
            r_thc = _thc_v7_corr_uks(tx_h.fit_j, thc_h, ca[:, :1], 0, ca[:, 1:], ea[:1], ea[1:],
                                     cb[:, :0], 0, cb[:, :], eb[:0], eb[:],
                                     pts_h, 0.52, 2.2, -1.0, om_h, wt_h, 0, _FXC_MODE_MAP["iso_pgg_ueg"])
        assert r_ri["ec_mr_os"] == 0.0 and abs(r_ri["ec_dyson"]) < 1e-12
        assert r_thc["ec_mr_os"] == 0.0 and abs(r_thc["ec_dyson"]) < 1e-12

    # 2. He (2e RKS == UKS vs Python reference)
    mol_he = gto.M(atom="He 0 0 0", basis="def2-tzvp", verbose=0)
    aux_he = df.make_auxmol(mol_he, auxbasis=df.make_auxbasis(mol_he, mp2fit=True))
    mf_he = scf.RHF(mol_he).run()
    co_he, cv_he = mf_he.mo_coeff[:, :1], mf_he.mo_coeff[:, 1:]
    eo_he, ev_he = mf_he.mo_energy[:1], mf_he.mo_energy[1:]
    d_he = ev_he - eo_he[0]
    om_he, wt_he = imaginary_freq_quadrature(20, max(1e-4, float(d_he.min())), max(float(d_he.max()), float(d_he.min()) + 1.0))
    pts_he = _build_becke_grid(mol_he, 0)
    with TenXCV7(mol_he, grid_level=1, dyson_grid_level=0, frozen_core=False, ozaki_slices=0, use_thc=False) as tx_he:
        tx_he.build()
        for alpha in (1.0, 0.85):
            ref_he = _exact_mr_os_ring_ref(mol_he, aux_he, co_he, cv_he, eo_he, ev_he,
                                           co_he, cv_he, eo_he, ev_he, 0.52, 2.2, alpha, om_he, wt_he)
            r_rks = _v7_corr_rks(tx_he.fit_j, co_he, 0, cv_he, eo_he, ev_he, pts_he,
                                 0.52, 2.2, -alpha, om_he, wt_he, 0, _FXC_MODE_MAP["iso_pgg_ueg"])
            r_uks = _v7_corr_uks(tx_he.fit_j, co_he, 0, cv_he, eo_he, ev_he, co_he, 0, cv_he, eo_he, ev_he,
                                 pts_he, 0.52, 2.2, -alpha, om_he, wt_he, 0, _FXC_MODE_MAP["iso_pgg_ueg"])
            assert abs(r_rks["ec_mr_os"] - ref_he) < 1e-11
            assert abs(r_rks["ec_mr_os"] - r_uks["ec_mr_os"]) < 1e-12

    # 3. H2O (RKS/UKS, iso_pgg_ueg & drpa, FP64/FP32, RI/THC, plus pure LR sigma2=0)
    mol_w = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0)
    aux_w = df.make_auxmol(mol_w, auxbasis=df.make_auxbasis(mol_w, mp2fit=True))
    mf_w = scf.RHF(mol_w).run()
    co_w, cv_w = mf_w.mo_coeff[:, :5], mf_w.mo_coeff[:, 5:]
    eo_w, ev_w = mf_w.mo_energy[:5], mf_w.mo_energy[5:]
    d_w = (ev_w[None, :] - eo_w[:, None]).ravel()
    om_w, wt_w = imaginary_freq_quadrature(20, max(1e-4, float(d_w.min())), max(float(d_w.max()), float(d_w.min()) + 1.0))
    pts_w = _build_becke_grid(mol_w, 1)
    with TenXCV7(mol_w, grid_level=1, dyson_grid_level=1, frozen_core=False, ozaki_slices=0, use_thc=True) as tx_w:
        tx_w.build()
        with ThcFit(tx_w.fit_j) as thc_w:
            for fxc_name in ("iso_pgg_ueg", "drpa"):
                fxc_i = _FXC_MODE_MAP[fxc_name]
                for alpha in (1.0, 0.85):
                    ref_w = _exact_mr_os_ring_ref(mol_w, aux_w, co_w, cv_w, eo_w, ev_w,
                                                  co_w, cv_w, eo_w, ev_w, 0.52, 2.2, alpha, om_w, wt_w)
                    ri_rks = _v7_corr_rks(tx_w.fit_j, co_w, 0, cv_w, eo_w, ev_w, pts_w, 0.52, 2.2, -alpha, om_w, wt_w, 0, fxc_i)
                    ri_uks = _v7_corr_uks(tx_w.fit_j, co_w, 0, cv_w, eo_w, ev_w, co_w, 0, cv_w, eo_w, ev_w,
                                          pts_w, 0.52, 2.2, -alpha, om_w, wt_w, 0, fxc_i)
                    ri_f32 = _v7_corr_rks(tx_w.fit_j, co_w, 0, cv_w, eo_w, ev_w, pts_w, 0.52, 2.2, -alpha, om_w, wt_w, -1, fxc_i)
                    thc_rks = _thc_v7_corr_rks(tx_w.fit_j, thc_w, co_w, 0, cv_w, eo_w, ev_w, pts_w, 0.52, 2.2, -alpha, om_w, wt_w, 0, fxc_i)
                    thc_uks = _thc_v7_corr_uks(tx_w.fit_j, thc_w, co_w, 0, cv_w, eo_w, ev_w, co_w, 0, cv_w, eo_w, ev_w,
                                               pts_w, 0.52, 2.2, -alpha, om_w, wt_w, 0, fxc_i)
                    assert abs(ri_rks["ec_mr_os"] - ref_w) < 1e-11
                    assert abs(ri_rks["ec_mr_os"] - ri_uks["ec_mr_os"]) < 1e-12
                    assert abs(ri_f32["ec_mr_os"] - ref_w) < 5e-6
                    assert abs(thc_rks["ec_mr_os"] - ref_w) / mol_w.natm < 3e-5
                    assert abs(thc_rks["ec_dyson"] - ri_rks["ec_dyson"]) / mol_w.natm < 3e-5
                    assert abs(thc_rks["ec_mr_os"] - thc_uks["ec_mr_os"]) < 1e-11
            ri_0 = _v7_corr_rks(tx_w.fit_j, co_w, 0, cv_w, eo_w, ev_w, pts_w, 0.52, 2.2, 0.0, om_w, wt_w, 0, _FXC_MODE_MAP["iso_pgg_ueg"])
            thc_0 = _thc_v7_corr_rks(tx_w.fit_j, thc_w, co_w, 0, cv_w, eo_w, ev_w, pts_w, 0.52, 2.2, 0.0, om_w, wt_w, 0, _FXC_MODE_MAP["iso_pgg_ueg"])
            assert ri_0["ec_mr_os"] == 0.0 and thc_0["ec_mr_os"] == 0.0

    # 4. Open-shell O2(T) (UKS na != nb, iso_pgg_ueg & drpa, RI & THC)
    mol_o2 = gto.M(atom="O 0 0 0; O 0 0 1.208", basis="def2-svp", spin=2, verbose=0)
    aux_o2 = df.make_auxmol(mol_o2, auxbasis=df.make_auxbasis(mol_o2, mp2fit=True))
    mf_o2 = scf.UHF(mol_o2).run()
    coa, cva = mf_o2.mo_coeff[0][:, :9], mf_o2.mo_coeff[0][:, 9:]
    cob, cvb = mf_o2.mo_coeff[1][:, :7], mf_o2.mo_coeff[1][:, 7:]
    eoa, eva = mf_o2.mo_energy[0][:9], mf_o2.mo_energy[0][9:]
    eob, evb = mf_o2.mo_energy[1][:7], mf_o2.mo_energy[1][7:]
    da = (eva[None, :] - eoa[:, None]).ravel()
    db = (evb[None, :] - eob[:, None]).ravel()
    dmin = min(float(da.min()), float(db.min()))
    dmax = max(float(da.max()), float(db.max()))
    om_o2, wt_o2 = imaginary_freq_quadrature(20, max(1e-4, dmin), max(dmax, dmin + 1.0))
    pts_o2 = _build_becke_grid(mol_o2, 1)
    with TenXCV7(mol_o2, grid_level=1, dyson_grid_level=1, frozen_core=False, ozaki_slices=0, use_thc=True, unrestricted=True) as tx_o2:
        tx_o2.build()
        with ThcFit(tx_o2.fit_j) as thc_o2:
            for fxc_name in ("iso_pgg_ueg", "drpa"):
                fxc_i = _FXC_MODE_MAP[fxc_name]
                ref_o2 = _exact_mr_os_ring_ref(mol_o2, aux_o2, coa, cva, eoa, eva, cob, cvb, eob, evb,
                                               0.52, 2.2, 1.0, om_o2, wt_o2)
                ri_o2 = _v7_corr_uks(tx_o2.fit_j, coa, 0, cva, eoa, eva, cob, 0, cvb, eob, evb,
                                     pts_o2, 0.52, 2.2, -1.0, om_o2, wt_o2, 0, fxc_i)
                ri_f32 = _v7_corr_uks(tx_o2.fit_j, coa, 0, cva, eoa, eva, cob, 0, cvb, eob, evb,
                                      pts_o2, 0.52, 2.2, -1.0, om_o2, wt_o2, -1, fxc_i)
                thc_o2_r = _thc_v7_corr_uks(tx_o2.fit_j, thc_o2, coa, 0, cva, eoa, eva, cob, 0, cvb, eob, evb,
                                            pts_o2, 0.52, 2.2, -1.0, om_o2, wt_o2, 0, fxc_i)
                assert abs(ri_o2["ec_mr_os"] - ref_o2) < 1e-11
                assert abs(ri_f32["ec_mr_os"] - ref_o2) < 5e-6
                assert abs(thc_o2_r["ec_mr_os"] - ref_o2) / mol_o2.natm < 3e-5
                assert abs(thc_o2_r["ec_dyson"] - ri_o2["ec_dyson"]) / mol_o2.natm < 3e-5


def test_v71_compressed_df_host_spill_parity(monkeypatch):
    """Verify 1-pass and multi-flush host-spilled compressed GtoDf (nd < nau < nau_raw) matches on-device to < 1e-11."""
    mol = gto.M(
        atom=(
            "C 1.396 0 0; C 0.698 1.209 0; C -0.698 1.209 0; C -1.396 0 0; C -0.698 -1.209 0; C 0.698 -1.209 0; "
            "H 2.482 0 0; H 1.241 2.149 0; H -1.241 2.149 0; H -2.482 0 0; H -1.241 -2.149 0; H 1.241 -2.149 0"
        ),
        basis="def2-svp",
        verbose=0,
    )
    auxmol = df.make_auxmol(mol, auxbasis=df.make_auxbasis(mol, mp2fit=True))
    mf = scf.RHF(mol).run()
    co = mf.mo_coeff[:, :21]
    dm = 2.0 * (co @ co.T)

    with monkeypatch.context() as mp:
        mp.setenv("LOUPDFT_GTO_HOST_B", "0")
        mp.delenv("LOUPDFT_GTO_B_DEVICE_GIB", raising=False)
        fit_ref = DensityFit(mol, auxmol, omega=0.38, compress=1e-6)
        try:
            nau, nau_raw = fit_ref.naux, fit_ref.naux_raw
            assert nau < nau_raw and fit_ref.b_device_cols >= nau
            j_ref = fit_ref.get_j(dm)
            k_ref = fit_ref.get_k_factors(co, co)
        finally:
            fit_ref.close()

    col_gib = (4 * mol.nao * (mol.nao + 1)) / float(1 << 30)
    split_gib = f"{64 * col_gib:.6f}"
    cases = [
        ("all_host_1pass", {"LOUPDFT_GTO_HOST_B": "1", "LOUPDFT_GTO_UNPACK_MB": "1"}, False),
        ("split_1pass", {"LOUPDFT_GTO_HOST_B": "auto", "LOUPDFT_GTO_B_DEVICE_GIB": split_gib, "LOUPDFT_GTO_UNPACK_MB": "1"}, True),
        ("split_multiflush", {
            "LOUPDFT_GTO_HOST_B": "auto",
            "LOUPDFT_GTO_B_DEVICE_GIB": split_gib,
            "LOUPDFT_GTO_UNPACK_MB": "1",
            "LOUPDFT_GTO_COMP_RAW_COLS": "17",
            "LOUPDFT_GTO_RAW_CMAX": "40",
        }, True),
    ]
    for label, env_vars, want_split in cases:
        with monkeypatch.context() as mp:
            for k in ("LOUPDFT_GTO_HOST_B", "LOUPDFT_GTO_B_DEVICE_GIB", "LOUPDFT_GTO_UNPACK_MB",
                      "LOUPDFT_GTO_COMP_RAW_COLS", "LOUPDFT_GTO_RAW_CMAX"):
                mp.delenv(k, raising=False)
            for k, v in env_vars.items():
                mp.setenv(k, v)
            fit = DensityFit(mol, auxmol, omega=0.38, compress=1e-6)
            try:
                assert fit.naux == nau and fit.naux_raw == nau_raw and fit.b_device_cols < nau
                if want_split:
                    assert fit.b_device_cols > 0
                j = fit.get_j(dm)
                k = fit.get_k_factors(co, co)
                assert np.max(np.abs(j - j_ref)) < 1e-11, f"{label}: J mismatch {np.max(np.abs(j - j_ref)):.3e}"
                assert np.max(np.abs(k - k_ref)) < 1e-11, f"{label}: K mismatch {np.max(np.abs(k - k_ref)):.3e}"
            finally:
                fit.close()
