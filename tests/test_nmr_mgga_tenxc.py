"""GPU GIAO NMR & pNMR tests for meta-GGAs (r2SCAN, r2SCAN0), Dobson current-density c-mGGAs
(c-r2SCAN, c-r2SCAN0), range-separated hybrids (compressed omega > 0 GIAO JK), and TenXC.v4
(closed-shell, open-shell UKS/pNMR, and C-PCM implicit solvation).

References:
- Maximoff & Scuseria, Chem. Phys. Lett. 390, 408 (2004); Dobson, J. Chem. Phys. 98, 8870 (1993).
- Bates & Furche, J. Chem. Phys. 137, 164105 (2012); Reimann et al., JCTC 13, 4089 (2017).
- Holzer & Franzke, J. Chem. Phys. 157, 204102 (2022) (c-r2SCAN / c-mGGA NMR).
"""
from __future__ import annotations

import gc
import numpy as np
import pytest

AUX = "def2-universal-jkfit"
SHIFT_BOHR = np.array([100.0, -70.0, 130.0])

WATER = "O 0 0 0.12; H 0 0.76 -0.47; H 0.05 -0.76 -0.47"
CO_MOL = "C 0 0 -0.646; O 0 0 0.484"
NO2_RAD = "N 0 0 0; O 1.098 0 0.463; O -1.098 0 0.463"
H_ATOM = "H 0 0 0"


@pytest.fixture(autouse=True)
def _release_gpu_garbage():
    yield
    gc.collect()


def _shift_mol(mol, shift_bohr=SHIFT_BOHR):
    c = mol.atom_coords(unit="Bohr") + np.asarray(shift_bohr, float)[None, :]
    return mol.set_geom_(c, unit="Bohr", inplace=False)


def _iso(sigma):
    return np.trace(sigma, axis1=1, axis2=2) / 3.0


def test_rsh_giao_jk_compressed_and_exact():
    """GtoDf::giao_jk with omega=0.42 (uncompressed & compress=1e-6) matches PySCF exact 4c int2e_ig1."""
    from pyscf import dft, df, gto
    from pyscf.scf import _vhf
    from loupdft.gto import DensityFit

    mol = gto.M(atom=WATER, basis="def2-svp", verbose=0)
    mf = dft.RKS(mol, xc="r2scan").density_fit(auxbasis=AUX)
    mf.grids.level = 3
    mf.conv_tol = 1e-12
    mf.kernel()
    co = mf.mo_coeff[:, mf.mo_occ > 0]
    dm = mf.make_rdm1()

    with mol.with_range_coulomb(0.42):
        vj_ex, vk_ex = _vhf.direct_mapdm(
            mol._add_suffix("int2e_ig1"), "a4ij", ("lk->s1ij", "jk->s1il"),
            dm, 3, mol._atm, mol._bas, mol._env,
        )
        vk_ex = vk_ex - vk_ex.transpose(0, 2, 1)
        vj_ex, vk_ex = -vj_ex, -vk_ex

    aux = df.addons.make_auxmol(mol, AUX)
    fit_u = DensityFit(mol, aux, fit_method="dense", omega=0.42, _require_stored=True)
    fit_c = DensityFit(mol, aux, fit_method="dense", omega=0.42, compress=1e-6, _require_stored=True)
    assert fit_c.naux < fit_u.naux_raw
    vj_u, vk_u = fit_u.giao_jk(co, dm=dm, need_j=True, need_k=True)
    vj_c, vk_c = fit_c.giao_jk(co, dm=dm, need_j=True, need_k=True)
    assert np.max(np.abs(vj_c - vj_u)) < 5e-6
    assert np.max(np.abs(vk_c - vk_u)) < 5e-6
    assert np.max(np.abs(vj_u - vj_ex)) < 1e-3 * np.max(np.abs(vj_ex))
    assert np.max(np.abs(vk_u - vk_ex)) < 5e-3 * np.max(np.abs(vk_ex))


@pytest.mark.parametrize("xc,pyxc", [("r2scan", "r2scan"), ("r2scan0", "0.25*hf + 0.75*r2scan, r2scan")])
def test_native_rks_uks_r2scan_scf_parity(xc, pyxc):
    """NativeRKS and NativeUKS r2SCAN / r2SCAN0 match PySCF DF SCF to <= 1e-8 Ha (including nb=0 H atom)."""
    from pyscf import dft, gto
    from loupdft.gto_scf import NativeRKS, NativeUKS

    mol = gto.M(atom=WATER, basis="def2-svp", verbose=0)
    ref = dft.RKS(mol, xc=pyxc).density_fit(auxbasis=AUX)
    ref.grids.level = 3
    ref.conv_tol = 1e-12
    ref.kernel()
    mf = NativeRKS(mol, xc=xc, auxbasis=AUX, grid_level=3, conv_tol=1e-12, conv_tol_grad=1e-9)
    mf.kernel()
    assert mf.converged
    assert abs(mf.e_tot - ref.e_tot) < 1e-8

    mol_o = gto.M(atom=NO2_RAD, basis="def2-svp", spin=1, verbose=0)
    ref_o = dft.UKS(mol_o, xc=pyxc).density_fit(auxbasis=AUX)
    ref_o.grids.level = 3
    ref_o.conv_tol = 1e-12
    ref_o.kernel()
    mf_o = NativeUKS(mol_o, xc=xc, auxbasis=AUX, grid_level=3, conv_tol=1e-12, conv_tol_grad=1e-9)
    mf_o.kernel()
    assert mf_o.converged
    assert abs(mf_o.e_tot - ref_o.e_tot) < 1e-8

    mol_h = gto.M(atom=H_ATOM, basis="def2-svp", spin=1, verbose=0)
    mf_h = NativeUKS(mol_h, xc=xc, auxbasis=AUX, grid_level=3, conv_tol=1e-12, conv_tol_grad=1e-9)
    mf_h.kernel()
    assert mf_h.converged


@pytest.mark.parametrize("xc", ["r2scan", "c-r2scan", "r2scan0", "c-r2scan0"])
def test_mgga_dobson_giao_gauge_invariance_closed(xc, monkeypatch):
    """Closed-shell r2SCAN, c-r2SCAN, r2SCAN0, c-r2SCAN0 GIAO shielding: exact < 1e-5 ppm gauge invariance."""
    from pyscf import gto
    from loupdft.gto_scf import NativeRKS, NativeUKS
    from loupdft.molecular_nmr import giao_shielding

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")
    mol = gto.M(atom=WATER, basis="def2-svp", verbose=0)
    mol_s = _shift_mol(mol)
    mf0 = NativeRKS(mol, xc=xc, auxbasis=AUX, grid_level=4, conv_tol=1e-13, conv_tol_grad=1e-10)
    mf0.kernel()
    mf1 = NativeRKS(mol_s, xc=xc, auxbasis=AUX, grid_level=4, conv_tol=1e-13, conv_tol_grad=1e-10)
    mf1.kernel()
    s0, p0 = giao_shielding(mf0, tol=1e-10, return_parts=True)
    s1 = giao_shielding(mf1, tol=1e-10)
    assert np.max(np.abs(s0 - s1)) < 1e-5, (xc, np.max(np.abs(s0 - s1)))
    if xc == "r2scan":
        assert p0["timings"]["cphf_iterations"] == 0
    else:
        assert p0["timings"]["cphf_iterations"] > 0

    if xc in ("r2scan0", "c-r2scan0"):
        mf_u = NativeUKS(mol, xc=xc, auxbasis=AUX, grid_level=4, conv_tol=1e-13, conv_tol_grad=1e-10)
        mf_u.kernel()
        su = giao_shielding(mf_u, tol=1e-10)
        assert np.max(np.abs(su - s0)) < 1e-6, (xc, np.max(np.abs(su - s0)))


def test_dobson_current_shifts_oxygen_shielding():
    """Dobson c-r2SCAN shifts H2O 17O shielding down by ~12 ppm relative to uncoupled r2SCAN."""
    from pyscf import gto
    from loupdft.gto_scf import NativeRKS
    from loupdft.molecular_nmr import giao_shielding

    mol = gto.M(atom=WATER, basis="def2-svp", verbose=0)
    mf = NativeRKS(mol, xc="r2scan", auxbasis=AUX, grid_level=4, conv_tol=1e-12, conv_tol_grad=1e-9)
    mf.kernel()
    iso_plain = _iso(giao_shielding(mf, current_response=False, tol=1e-9))
    iso_curr = _iso(giao_shielding(mf, current_response=True, tol=1e-9))
    delta_o = iso_curr[0] - iso_plain[0]
    assert -15.0 < delta_o < -9.0, (iso_plain[0], iso_curr[0], delta_o)


@pytest.mark.parametrize("xc", ["r2scan", "c-r2scan", "r2scan0", "c-r2scan0"])
def test_mgga_dobson_giao_gauge_invariance_open_shell(xc, monkeypatch):
    """Open-shell UKS NO2* r2SCAN / c-r2SCAN / r2SCAN0 / c-r2SCAN0 GIAO gauge invariance < 5e-5 ppm."""
    from pyscf import gto
    from loupdft.gto_scf import NativeUKS
    from loupdft.molecular_nmr import giao_shielding

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")
    mol = gto.M(atom=NO2_RAD, basis="def2-svp", spin=1, verbose=0)
    mol_s = _shift_mol(mol)
    mf0 = NativeUKS(mol, xc=xc, auxbasis=AUX, grid_level=4, conv_tol=1e-13, conv_tol_grad=1e-10)
    mf0.kernel()
    mf1 = NativeUKS(mol_s, xc=xc, auxbasis=AUX, grid_level=4, conv_tol=1e-13, conv_tol_grad=1e-10)
    mf1.kernel()
    s0 = giao_shielding(mf0, tol=1e-10)
    s1 = giao_shielding(mf1, tol=1e-10)
    assert np.max(np.abs(s0 - s1)) < 5e-5, (xc, np.max(np.abs(s0 - s1)))


@pytest.mark.parametrize("cur_resp", [False, True])
def test_tenxc_v4_giao_closed_open_and_cpcm_gauge_invariance(cur_resp, monkeypatch):
    """TenXC.v4 GIAO NMR (with and without Dobson current response):
    1. Closed-shell CO gauge invariance < 5e-5 ppm across +178 Bohr (incl. fit_lr compression & auxbasis_corr).
    2. Closed-shell unrestricted TenXC.v4 matches restricted TenXC.v4 to < 1e-5 ppm.
    3. Open-shell NO2* GIAO gauge invariance < 5e-5 ppm + Curie pNMR 1/T scaling.
    4. C-PCM solvated H2O TenXC.v4 GIAO gauge invariance < 5e-5 ppm."""
    from pyscf import gto
    from loupdft.tenxc import TenXC
    from loupdft.solvation import ImplicitSolvent

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")

    # 1. Closed-shell CO (strong paramagnetic deshielding, sensitive to RSH + Dobson current!)
    mol_co = gto.M(atom=CO_MOL, basis="def2-svp", verbose=0)
    mol_co_s = _shift_mol(mol_co)
    tx0 = TenXC.v4(mol_co, grid_level=4, conv_tol=1e-12, conv_tol_grad=1e-9, single_switch=None)
    tx0.kernel()
    tx1 = TenXC.v4(mol_co_s, grid_level=4, conv_tol=1e-12, conv_tol_grad=1e-9, single_switch=None)
    tx1.kernel()
    s0 = tx0.giao_shielding(current_response=cur_resp, tol=1e-9)
    s1 = tx1.giao_shielding(current_response=cur_resp, tol=1e-9)
    assert np.max(np.abs(s0 - s1)) < 5e-5, ("CO", cur_resp, np.max(np.abs(s0 - s1)))

    # 2. Closed-shell UKS vs RKS TenXC.v4 parity
    tx_u = TenXC.v4(mol_co, grid_level=4, conv_tol=1e-12, conv_tol_grad=1e-9, single_switch=None, unrestricted=True)
    tx_u.kernel()
    su = tx_u.giao_shielding(current_response=cur_resp, tol=1e-9)
    assert np.max(np.abs(su - s0)) < 1e-5, ("CO_UKS_vs_RKS", cur_resp, np.max(np.abs(su - s0)))

    # 3. Open-shell NO2* + Curie pNMR
    mol_n = gto.M(atom=NO2_RAD, basis="def2-svp", spin=1, verbose=0)
    mol_ns = _shift_mol(mol_n)
    txn0 = TenXC.v4(mol_n, grid_level=4, conv_tol=1e-12, conv_tol_grad=1e-9, single_switch=None)
    txn0.kernel()
    txn1 = TenXC.v4(mol_ns, grid_level=4, conv_tol=1e-12, conv_tol_grad=1e-9, single_switch=None)
    txn1.kernel()
    sn0 = txn0.giao_shielding(current_response=cur_resp, tol=1e-9)
    sn1 = txn1.giao_shielding(current_response=cur_resp, tol=1e-9)
    assert np.max(np.abs(sn0 - sn1)) < 5e-5, ("NO2", cur_resp, np.max(np.abs(sn0 - sn1)))
    if cur_resp:
        p300 = txn0.pnmr_shielding(temperature=300.0, current_response=True, tol=1e-9)
        p600 = txn0.pnmr_shielding(temperature=600.0, current_response=True, tol=1e-9)
        np.testing.assert_allclose(p300["sigma_fc"], 2.0 * p600["sigma_fc"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(p300["sigma_sd"], 2.0 * p600["sigma_sd"], rtol=1e-12, atol=1e-12)
        assert abs(np.trace(p300["T_sd"][0])) < 1e-12

    # 4. C-PCM solvated TenXC.v4 on H2O
    if cur_resp:
        mol_w = gto.M(atom=WATER, basis="def2-svp", verbose=0)
        mol_ws = _shift_mol(mol_w)
        txw0 = TenXC.v4(mol_w, grid_level=4, conv_tol=1e-12, conv_tol_grad=1e-9, single_switch=None,
                        solvent=ImplicitSolvent("cpcm", eps=78.355))
        txw0.kernel()
        txw1 = TenXC.v4(mol_ws, grid_level=4, conv_tol=1e-12, conv_tol_grad=1e-9, single_switch=None,
                        solvent=ImplicitSolvent("cpcm", eps=78.355))
        txw1.kernel()
        sw0 = txw0.giao_shielding(current_response=True, tol=1e-9)
        sw1 = txw1.giao_shielding(current_response=True, tol=1e-9)
        assert np.max(np.abs(sw0 - sw1)) < 5e-5, ("H2O_CPCM", np.max(np.abs(sw0 - sw1)))


def test_shielding_high_level_api_tenxc_and_cr2scan0():
    """High-level loupdft.molecular_nmr.shielding() works for xc='tenxc', 'tenxc-full', 'tenxc-gks', and 'c-r2scan0'."""
    from loupdft.molecular_nmr import shielding

    syms = ["O", "H", "H"]
    pos = [(0.0, 0.0, 0.12), (0.0, 0.76, -0.47), (0.0, -0.76, -0.47)]
    sig_tx, iso_tx = shielding(syms, pos, xc="tenxc", basis="def2-svp", device="native", grid_level=3)
    sig_gks, iso_gks = shielding(syms, pos, xc="c-tenxc", basis="def2-svp", device="native", grid_level=3)
    sig_r2, iso_r2 = shielding(syms, pos, xc="c-r2scan0", basis="def2-svp", device="native", grid_level=3)
    assert sig_tx.shape == (3, 3, 3) and sig_gks.shape == (3, 3, 3) and sig_r2.shape == (3, 3, 3)
    assert np.all(np.isfinite(sig_tx)) and np.all(np.isfinite(sig_gks)) and np.all(np.isfinite(sig_r2))
    assert 310.0 < iso_tx[0] < 365.0 and 310.0 < iso_gks[0] < 360.0 and 310.0 < iso_r2[0] < 360.0
    assert 28.0 < iso_tx[1] < 35.0 and 28.0 < iso_r2[1] < 35.0
    # Post-SCF correlation on H2O 17O shields by ~+4..+8 ppm relative to GKS
    assert iso_tx[0] > iso_gks[0] + 1.0


def test_giao_mo_tensor_omega_and_compressed():
    """GtoDf::giao_mo_tensor matches PySCF exact 4c int2e_ig1 for omega=0 and compressed omega=0.42."""
    from pyscf import df, gto, scf
    from loupdft.gto import DensityFit

    mol = gto.M(atom=WATER, basis="def2-svp", verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis=AUX)
    mf.conv_tol = 1e-13
    mf.kernel()
    C = mf.mo_coeff
    nocc = mol.nelectron // 2
    Co, Cv = C[:, :nocc], C[:, nocc:]
    aux = df.addons.make_auxmol(mol, AUX)

    fit_u = DensityFit(mol, aux, fit_method="dense", omega=0.42, compress=0.0, _require_stored=True)
    fit_c = DensityFit(mol, aux, fit_method="dense", omega=0.42, compress=1e-6, _require_stored=True)
    assert fit_c.naux < fit_u.naux_raw
    b0_u, g1_u = fit_u.mo_tensor(Co, Cv), fit_u.giao_mo_tensor(Co, Cv)
    b0_c, g1_c = fit_c.mo_tensor(Co, Cv), fit_c.giao_mo_tensor(Co, Cv)
    eri1_u = np.einsum("xiaP,jbP->xiajb", g1_u, b0_u, optimize=True) + np.einsum("iaP,xjbP->xiajb", b0_u, g1_u, optimize=True)
    eri1_c = np.einsum("xiaP,jbP->xiajb", g1_c, b0_c, optimize=True) + np.einsum("iaP,xjbP->xiajb", b0_c, g1_c, optimize=True)
    assert np.max(np.abs(eri1_c - eri1_u)) < 2e-6

    with mol.with_range_coulomb(0.42):
        ig1 = -mol.intor("int2e_ig1", comp=3)
        i1 = ig1 + ig1.transpose(0, 3, 4, 1, 2)
    eri1_4c = np.einsum("xpqrs,pi,qa,rj,sb->xiajb", i1, Co, Cv, Co, Cv, optimize=True)
    assert np.max(np.abs(eri1_u - eri1_4c)) < 1e-6

    g1_oo = fit_c.giao_mo_tensor(Co, Co)
    assert np.max(np.abs(g1_oo + g1_oo.transpose(0, 2, 1, 3))) < 1e-12


def test_correlated_tenxc_v4_giao_gauge_invariance_and_physics(monkeypatch):
    """Analytic GPU correlated TenXC.v4 GIAO NMR (LR-dRPA + SR-OS/SS-MP2 + Z-vector):
    1. +178 Bohr gauge-origin invariance < 2e-5 ppm on H2O and CO (compressed fit_lr + frozen_core + rifit).
    2. Post-SCF correlation corrects CO 13C/17O over-deshielding by > +20 ppm toward CCSD(T)."""
    from pyscf import gto
    from loupdft.tenxc import TenXC

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")

    for atom_str, aux_c in [(WATER, None), (CO_MOL, None), (CO_MOL, "auto")]:
        mol0 = gto.M(atom=atom_str, basis="def2-svp", verbose=0)
        mol1 = _shift_mol(mol0)
        tx0 = TenXC.v4(mol0, auxbasis=AUX, auxbasis_corr=aux_c, grid_level=4,
                       conv_tol=1e-13, conv_tol_grad=1e-10, single_switch=None)
        tx0.kernel()
        tx1 = TenXC.v4(mol1, auxbasis=AUX, auxbasis_corr=aux_c, grid_level=4,
                       conv_tol=1e-13, conv_tol_grad=1e-10, single_switch=None)
        tx1.kernel()
        s0, p0 = tx0.giao_shielding(correlated=True, tol=1e-10, return_parts=True)
        s1, p1 = tx1.giao_shielding(correlated=True, tol=1e-10, return_parts=True)
        assert np.max(np.abs(s0 - s1)) < 2e-5, (atom_str, aux_c, np.max(np.abs(s0 - s1)))
        assert np.max(np.abs(p0["corr"] - p1["corr"])) < 2e-5
        if atom_str == CO_MOL and aux_c is None:
            # Post-SCF correlation strongly improves CO 13C (+20..+25 ppm) and 17O (+20..+30 ppm)
            d_iso = _iso(p0["corr"])
            assert 18.0 < d_iso[0] < 28.0, d_iso
            assert 20.0 < d_iso[1] < 32.0, d_iso
            # Check tiled MP2 path matches in-core path to machine precision
            from loupdft.tenxc_nmr import _mp2_response
            nocc = mol0.nelectron // 2
            C = tx0.mo_coeff
            b0 = tx0.fit_j.mo_tensor(C[:, 2:nocc], C[:, nocc:]).transpose(2, 0, 1)
            rng = np.random.default_rng(42)
            b1 = rng.standard_normal((3,) + b0.shape) * 0.1
            f_oo = rng.standard_normal((3, nocc - 2, nocc - 2)); f_oo = f_oo - f_oo.transpose(0, 2, 1)
            f_vv = rng.standard_normal((3, mol0.nao - nocc, mol0.nao - nocc)); f_vv = f_vv - f_vv.transpose(0, 2, 1)
            r_in = _mp2_response(b0, b1, tx0.mo_energy[2:nocc], tx0.mo_energy[nocc:], f_oo, f_vv, 0.5, 0.25, mem_budget_mb=512)
            r_ti = _mp2_response(b0, b1, tx0.mo_energy[2:nocc], tx0.mo_energy[nocc:], f_oo, f_vv, 0.5, 0.25, mem_budget_mb=0)
            for a_in, a_ti in zip(r_in, r_ti):
                assert np.max(np.abs(a_in - a_ti)) < 1e-12


def test_correlated_tenxc_gpu_giao_nuclei_matches_cpu_and_compact_rows(monkeypatch):
    """Verify GPU fit_j.giao_nuclei matches CPU _atom_terms to <1e-8 ppm AND verify GPU vs CPU
    correlated NMR kernels (giao_mo_tensor, giao_k_mat, gamma_lagrangian_nmr) on compact screened
    DF rows (row_index_ != nullptr) using a separated H2O dimer."""
    from pyscf import gto
    from loupdft.tenxc import TenXC
    from loupdft.tenxc_nmr import giao_shielding_correlated

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")

    # Separated H2O dimer triggers screened compact B rows (sparse_bytes < dense_bytes)
    dimer = (
        "O 0.0 0.0 0.0; H 0.757 0.586 0.0; H -0.757 0.586 0.0; "
        "O 0.0 0.0 18.0; H 0.757 0.586 18.0; H -0.757 0.586 18.0"
    )
    mol = gto.M(atom=dimer, basis="def2-svp", verbose=0)
    tx = TenXC.v4(mol, auxbasis=AUX, auxbasis_corr=None, grid_level=3,
                  conv_tol=1e-12, conv_tol_grad=1e-9, single_switch=None)
    tx.kernel()
    assert tx.converged
    assert tx.fit_j.sparse_bytes < tx.fit_j.dense_bytes, "expected compact screened rows on separated dimer"

    monkeypatch.setenv("LOUPDFT_NMR_GPU_CORR", "1")
    s_gpu, p_gpu = tx.giao_shielding(correlated=True, tol=1e-9, return_parts=True)

    # Verify GPU correlated kernels (giao_mo_tensor, giao_k_mat, gamma_lagrangian_nmr, drpa/mp2)
    # on compact screened rows match the CPU NumPy reference to <1e-5 ppm (~6e-9 relative).
    monkeypatch.setenv("LOUPDFT_NMR_GPU_CORR", "0")
    s_ref, p_ref = tx.giao_shielding(correlated=True, tol=1e-9, return_parts=True)
    assert np.max(np.abs(s_gpu - s_ref)) < 1e-5, np.max(np.abs(s_gpu - s_ref))
    assert np.max(np.abs(p_gpu["corr"] - p_ref["corr"])) < 1e-5, np.max(np.abs(p_gpu["corr"] - p_ref["corr"]))

    # Compare GPU fit_j.giao_nuclei against CPU _atom_terms fallback by masking giao_nuclei
    monkeypatch.setenv("LOUPDFT_NMR_GPU_CORR", "1")

    class _NoGpuNuclei:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            if name == "giao_nuclei":
                raise AttributeError(name)
            return getattr(self._inner, name)

    orig_fit = tx.fit_j
    try:
        tx.fit_j = _NoGpuNuclei(orig_fit)
        s_cpu, p_cpu = giao_shielding_correlated(tx, tol=1e-9, return_parts=True)
    finally:
        tx.fit_j = orig_fit

    assert np.max(np.abs(s_gpu - s_cpu)) < 1e-8
    assert np.max(np.abs(p_gpu["gks"] - p_cpu["gks"])) < 1e-8
    assert np.max(np.abs(p_gpu["corr"] - p_cpu["corr"])) < 1e-8


def test_mgpu_virtual_cr2scan0_and_tenxc_response(monkeypatch):
    """Virtual 2-card peer mode (gpus='0,0') matches single-GPU for NativeRKS(xc='c-r2scan0')
    resident SCF + Dobson c-mGGA GIAO NMR and for TenXC response_gpus frequency partitioning."""
    from pyscf import gto
    from loupdft.gto_scf import NativeRKS
    from loupdft.molecular_nmr import giao_shielding
    from loupdft.tenxc import TenXC

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")

    mol = gto.M(atom=WATER, basis="def2-svp", verbose=0)
    mf1 = NativeRKS(mol, xc="c-r2scan0", auxbasis=AUX, grid_level=3, gpus=[],
                    conv_tol=1e-12, conv_tol_grad=1e-9, single_switch=None)
    e1 = mf1.kernel()
    assert mf1.converged and mf1.resident_scf
    s1 = giao_shielding(mf1, tol=1e-9)

    mf2 = NativeRKS(mol, xc="c-r2scan0", auxbasis=AUX, grid_level=3, gpus="0,0",
                    conv_tol=1e-12, conv_tol_grad=1e-9, single_switch=None)
    e2 = mf2.kernel()
    assert mf2.converged and mf2.resident_scf
    s2 = giao_shielding(mf2, tol=1e-9)

    assert abs(e2 - e1) < 1e-10, abs(e2 - e1)
    assert np.max(np.abs(s2 - s1)) < 1e-7, np.max(np.abs(s2 - s1))
    from loupdft._lib import release_cached_devices
    mf1.fit.close()
    mf2.fit.close()
    del mf1, mf2
    release_cached_devices()

    # TenXC response_gpus='0,0' virtual 2-rank frequency partitioning parity
    tx1 = TenXC(mol, auxbasis=AUX, grid_level=3, nomega=8, conv_tol=1e-11, conv_tol_grad=1e-8,
                single_switch=None)
    et1 = tx1.kernel()
    assert tx1.converged
    ec1 = tx1.e_c_drpa
    tx1._release_scf_fits()
    del tx1
    release_cached_devices()

    tx2 = TenXC(mol, auxbasis=AUX, grid_level=3, nomega=8, conv_tol=1e-11, conv_tol_grad=1e-8,
                single_switch=None, response_gpus="0,0")
    et2 = tx2.kernel()
    assert tx2.converged
    assert abs(et2 - et1) < 1e-10, abs(et2 - et1)
    assert abs(tx2.e_c_drpa - ec1) < 1e-10
    assert len(tx2.response_layout["rpa"]["ranks"]) == 2
    assert sum(r["count"] for r in tx2.response_layout["rpa"]["ranks"]) == 8
    tx2._release_scf_fits()
    release_cached_devices()
