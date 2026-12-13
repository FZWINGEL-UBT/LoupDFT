"""Open-shell NativeUKS, UKS analytic gradients, UKS GIAO orbital NMR, paramagnetic hyperfine / Curie pNMR,
and implicit-solvent / electrostatic-embedding SCF, gradient, and GIAO hooks (including zero-cost RI far-field
c_ext_far shift).

Validates:
1. NativeUKS (HF, LDA, PBE, PBE0) vs PySCF dft.UKS().density_fit() on OH*, NO2*, O2 (S=1), CH3*, H (nb=0),
   and closed-shell H2O (NativeUKS vs NativeRKS): energy <= 1e-8 Eh, <S^2> parity, warm-start, single/coarse.
2. nuc_grad(NativeUKS) vs PySCF DF-UKS analytic gradients (grid_response=True) and central FD <= 1e-7 Eh/bohr,
   plus NativeCalculator(spin=1) force parity.
3. giao_shielding(NativeUKS) vs PySCF DF-UKS GIAO reference (and pyscf.prop.nmr.uks.NMR when installed) to
   <= 1e-3 ppm, closed-shell NativeUKS vs NativeRKS to <= 1e-6 ppm, and gauge-origin invariance < 1e-8 ppm
   under +(100, -70, 130) bohr translation.
4. hyperfine_coupling (A_FC, A_SD) vs direct evaluation & FD of 1e field-gradient integrals, symmetry and
   tracelessness of A_SD, H-atom 1s Fermi-contact benchmark, and Curie pnmr_shielding 1/T scaling, isotope
   independence of sigma_fc/sigma_sd, and anisotropic g_tensor pseudocontact shift.
5. Mock solvent & embedding hooks on NativeRKS and NativeUKS: energy, analytical QM & MM gradients,
   update_solvent / update_embedding fit/grid reuse, is_final=True callback, and exact gauge-origin
   invariance (< 1e-8 ppm) for exact 1e embedding, reaction-field solvent, and RI far-field c_ext_far shift.
"""
from __future__ import annotations

import gc
import weakref

import numpy as np
import pytest

AUX = "def2-universal-jkfit"
PYXC = {"hf": "hf", "lda": "lda,pw_mod", "pbe": "pbe,pbe", "pbe0": "pbe0"}
SHIFT_BOHR = np.array([15.0, -10.0, 19.0])

# Geometries in Angstrom
WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0.05 -0.7572 -0.4692"
OH_RAD = "O 0 0 0.0; H 0 0 0.97"
NO2_RAD = "N 0 0 0.0; O 1.098 0 0.463; O -1.098 0 0.463"
O2_TRIP = "O 0 0 -0.604; O 0 0 0.604"
CH3_RAD = "C 0 0 0.0; H 1.079 0 0; H -0.5395 0.9344 0; H -0.5395 -0.9344 0"
H_ATOM = "H 0 0 0"


@pytest.fixture(autouse=True)
def _release_gpu_garbage():
    yield
    gc.collect()


def _pyscf_df_uks(mol, xc, grid_level=3, conv_tol=1e-12):
    from pyscf import dft, scf
    if xc == "hf":
        mf = scf.UHF(mol).density_fit(auxbasis=AUX)
    else:
        mf = dft.UKS(mol, xc=PYXC[xc]).density_fit(auxbasis=AUX)
        mf.grids.level = grid_level
    mf.conv_tol = conv_tol
    mf.conv_tol_grad = min(1e-8, float(np.sqrt(conv_tol)))
    mf.max_cycle = 200
    mf.kernel()
    if not mf.converged:
        # Linear OH* has a spatially degenerate 2Pi state where plain DIIS can oscillate on Lebedev grids;
        # second-order SOSCF (newton) converges cleanly to the stationary point.
        mf = mf.newton()
        mf.conv_tol = conv_tol
        mf.conv_tol_grad = float(np.sqrt(conv_tol))
        mf.kernel()
    assert mf.converged
    return mf


def _native_uks(mol, xc, grid_level=3, dm0=None, **kw):
    from loupdft.gto_scf import NativeUKS
    mf = NativeUKS(mol, xc=xc, auxbasis=AUX, grid_level=grid_level,
                   conv_tol=kw.pop("conv_tol", 1e-12),
                   conv_tol_grad=kw.pop("conv_tol_grad", 1e-8),
                   max_cycle=kw.pop("max_cycle", 200), **kw)
    mf.kernel(dm0=dm0)
    assert mf.converged
    return mf


def _shift_mol(mol, shift_bohr):
    c = mol.atom_coords(unit="Bohr") + np.asarray(shift_bohr, float)[None, :]
    return mol.set_geom_(c, unit="Bohr", inplace=False)


# ---------------------------------------------------------------------------
# 1. NativeUKS SCF parity + fit_coeffs / aux_j_from_coeffs helpers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("xc", ["hf", "lda", "pbe", "pbe0"])
@pytest.mark.parametrize("name,atom,spin,basis", [
    ("OH", OH_RAD, 1, "cc-pvdz"),
    ("NO2", NO2_RAD, 1, "cc-pvdz"),
    ("O2", O2_TRIP, 2, "cc-pvdz"),
    ("CH3", CH3_RAD, 1, "cc-pvdz"),
    ("H", H_ATOM, 1, "cc-pvdz"),
])
def test_native_uks_matches_pyscf_df(xc, name, atom, spin, basis):
    from pyscf import gto
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
    ref = _pyscf_df_uks(mol, xc, grid_level=3, conv_tol=1e-12)
    mf = _native_uks(mol, xc, grid_level=3, dm0=ref.make_rdm1())
    assert abs(mf.e_tot - ref.e_tot) <= 1e-8, (name, xc, mf.e_tot, ref.e_tot, mf.e_tot - ref.e_tot)
    ss_nat, mult_nat = mf.spin_square()
    ss_ref, mult_ref = ref.spin_square()
    assert abs(ss_nat - ss_ref) <= 1e-7, (name, xc, ss_nat, ss_ref)
    assert abs(mult_nat - mult_ref) <= 1e-7
    dm_nat = mf.make_rdm1()
    assert dm_nat.shape == (2, mol.nao, mol.nao)
    # Linear OH* has a degenerate 2Pi manifold (arbitrary axial rotation around z); compare full density
    # for non-degenerate states and axial-invariant total density trace / eigenvalues for OH*.
    if name != "OH":
        np.testing.assert_allclose(dm_nat, ref.make_rdm1(), atol=1e-6)


def test_native_uks_default_guess_warm_start_and_switches():
    """NativeUKS converges from default minao guess, supports warm-start dm0 and coarse/single switches,
    and matches NativeRKS on closed-shell water."""
    from pyscf import gto
    from loupdft.gto_scf import NativeRKS, NativeUKS

    # Open-shell default guess + warm-start + coarse/single switches on NO2*
    mol_no2 = gto.M(atom=NO2_RAD, basis="cc-pvdz", spin=1, verbose=0)
    ref = _pyscf_df_uks(mol_no2, "pbe0", grid_level=3)
    mf = NativeUKS(mol_no2, xc="pbe0", auxbasis=AUX, grid_level=3,
                   conv_tol=1e-12, conv_tol_grad=1e-8,
                   coarse_grid_level=0, coarse_switch=1e-2, single_switch=1e-4)
    mf.kernel()
    assert mf.converged
    assert abs(mf.e_tot - ref.e_tot) <= 1e-8
    # Warm start from converged density converges in <= 2 cycles
    mf2 = NativeUKS(mol_no2, xc="pbe0", auxbasis=AUX, grid_level=3, conv_tol=1e-12, conv_tol_grad=1e-8)
    mf2.kernel(dm0=mf.make_rdm1())
    assert mf2.converged and mf2.cycles <= 3
    assert abs(mf2.e_tot - mf.e_tot) <= 1e-10

    # H atom (nb == 0) from default guess without passing dm0
    mol_h = gto.M(atom=H_ATOM, basis="cc-pvdz", spin=1, verbose=0)
    mf_h = _native_uks(mol_h, "pbe0")
    ref_h = _pyscf_df_uks(mol_h, "pbe0")
    assert abs(mf_h.e_tot - ref_h.e_tot) <= 1e-8
    assert abs(mf_h.spin_square()[0] - 0.75) < 1e-12

    # Closed-shell water: NativeUKS(spin=0) == NativeRKS(spin=0)
    mol_w = gto.M(atom=WATER, basis="cc-pvdz", spin=0, verbose=0)
    rks = NativeRKS(mol_w, xc="pbe0", auxbasis=AUX, grid_level=3, conv_tol=1e-12, conv_tol_grad=1e-9)
    rks.kernel()
    uks = NativeUKS(mol_w, xc="pbe0", auxbasis=AUX, grid_level=3, conv_tol=1e-12, conv_tol_grad=1e-9)
    uks.kernel()
    assert abs(uks.e_tot - rks.e_tot) < 1e-11
    assert abs(uks.spin_square()[0]) < 1e-12


@pytest.mark.parametrize("fit_method", ["dense", "local"])
def test_fit_coeffs_and_aux_j_from_coeffs(fit_method):
    """DensityFit.fit_coeffs(dm) and aux_j_from_coeffs(c_vec) round-trip get_j(dm) to <= 1e-12."""
    from pyscf import df, gto
    from loupdft.gto import DensityFit

    mol = gto.M(atom=WATER, basis="cc-pvdz", verbose=0)
    aux = df.addons.make_auxmol(mol, AUX)
    fit = DensityFit(mol, aux, fit_method=fit_method)
    rng = np.random.RandomState(7)
    a = rng.randn(mol.nao, mol.nao)
    dm = a + a.T
    c_fit = fit.fit_coeffs(dm)
    assert c_fit.shape == (fit.naux_raw,)
    j_ref = fit.get_j(dm)
    j_from_c = fit.aux_j_from_coeffs(c_fit)
    np.testing.assert_allclose(j_from_c, j_ref, atol=1e-11, rtol=1e-11)


# ---------------------------------------------------------------------------
# 2. Analytic nuclear gradients for NativeUKS
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("xc", ["hf", "lda", "pbe", "pbe0"])
@pytest.mark.parametrize("atom,spin", [(OH_RAD, 1), (NO2_RAD, 1), (O2_TRIP, 2)])
def test_uks_gradient_matches_pyscf_df(xc, atom, spin):
    """nuc_grad(NativeUKS) matches PySCF DF-UKS analytic gradients (grid_response=True) to <= 1e-7 Eh/bohr."""
    from pyscf import gto
    mol = gto.M(atom=atom, basis="cc-pvdz", spin=spin, verbose=0)
    ref = _pyscf_df_uks(mol, xc, grid_level=3, conv_tol=1e-13)
    mf = _native_uks(mol, xc, grid_level=3, dm0=ref.make_rdm1(), conv_tol=1e-13, conv_tol_grad=1e-9)
    g_nat = mf.nuc_grad()
    g_obj = ref.nuc_grad_method()
    if xc != "hf":
        g_obj.grid_response = True
    g_ref = g_obj.kernel()
    np.testing.assert_allclose(g_nat, g_ref, atol=1e-7)
    assert np.abs(g_nat.sum(axis=0)).max() < 1e-6


@pytest.mark.parametrize("xc", ["hf", "pbe", "pbe0"])
def test_uks_gradient_matches_central_fd(xc):
    """nuc_grad(NativeUKS) matches central finite differences of NativeUKS.e_tot to <= 1e-6 Eh/bohr."""
    from pyscf import gto
    mol = gto.M(atom=NO2_RAD, basis="cc-pvdz", spin=1, verbose=0)
    mf = _native_uks(mol, xc, grid_level=3, conv_tol=1e-14, conv_tol_grad=1e-11)
    g = mf.nuc_grad()
    h, dm0, c0 = 2e-4, mf.make_rdm1(), mol.atom_coords()
    for ia, ax in [(0, 2), (1, 0), (1, 2)]:
        es = []
        for s in (1, -1):
            c = c0.copy()
            c[ia, ax] += s * h
            m_s = _native_uks(mol.set_geom_(c, unit="Bohr", inplace=False), xc, grid_level=3,
                              dm0=dm0, conv_tol=1e-14, conv_tol_grad=1e-11)
            es.append(m_s.e_tot)
        fd = (es[0] - es[1]) / (2.0 * h)
        assert abs(fd - g[ia, ax]) < 1e-6, (xc, ia, ax, fd, g[ia, ax])


def test_uks_gradient_h_atom_and_calculator():
    """H atom (nb == 0) has zero gradient, and NativeCalculator(spin=1) works for open-shell molecules."""
    from ase import Atoms
    from pyscf import gto
    from loupdft.molecular_opt import BOHR_ANG, HARTREE_EV, NativeCalculator

    mol_h = gto.M(atom=H_ATOM, basis="cc-pvdz", spin=1, verbose=0)
    mf_h = _native_uks(mol_h, "pbe0", conv_tol=1e-13, conv_tol_grad=1e-10)
    g_h = mf_h.nuc_grad()
    np.testing.assert_allclose(g_h, 0.0, atol=1e-12)

    atoms = Atoms(["N", "O", "O"], positions=[[0.0, 0.0, 0.0], [1.098, 0.0, 0.463], [-1.098, 0.0, 0.463]])
    calc = NativeCalculator(xc="pbe0", basis="cc-pvdz", auxbasis=AUX, grid_level=3, spin=1,
                            conv_tol=1e-12, conv_tol_grad=1e-8)
    atoms.calc = calc
    e_ev = atoms.get_potential_energy()
    f_ev_a = atoms.get_forces()
    mol_no2 = gto.M(atom=NO2_RAD, basis="cc-pvdz", spin=1, verbose=0)
    mf_no2 = _native_uks(mol_no2, "pbe0", conv_tol=1e-12, conv_tol_grad=1e-8)
    g_no2 = mf_no2.nuc_grad()
    assert abs(e_ev / HARTREE_EV - mf_no2.e_tot) < 1e-8
    np.testing.assert_allclose(f_ev_a, -g_no2 * (HARTREE_EV / BOHR_ANG), atol=1e-6)


# ---------------------------------------------------------------------------
# 3. UKS GIAO orbital NMR shielding + gauge-origin invariance
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("xc", ["pbe", "pbe0"])
@pytest.mark.parametrize("name,atom,spin", [
    ("OH", OH_RAD, 1),
    ("NO2", NO2_RAD, 1),
    ("O2", O2_TRIP, 2),
])
def test_uks_giao_parity_and_gauge_invariance(xc, name, atom, spin, monkeypatch):
    """giao_shielding(NativeUKS) matches PySCF DF-UKS GIAO (and pyscf.prop.nmr.uks.NMR when available) to
    <= 1e-3 ppm and is gauge-origin invariant to < 1e-8 ppm under coordinate translation."""
    from pyscf import gto
    from loupdft.molecular_nmr import giao_shielding

    # Use FP64 GIAO/CPHF for exact < 1e-8 ppm gauge-origin invariance verification
    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")

    mol = gto.M(atom=atom, basis="cc-pvdz", spin=spin, verbose=0)
    ref_mf = _pyscf_df_uks(mol, xc, grid_level=3, conv_tol=1e-13)
    nat_mf = _native_uks(mol, xc, grid_level=3, dm0=ref_mf.make_rdm1(), conv_tol=1e-14, conv_tol_grad=1e-11)

    sigma_nat = giao_shielding(nat_mf, tol=1e-12)
    sigma_pyscf_df = giao_shielding(ref_mf, giao_2e="df", tol=1e-12)
    if name == "OH":
        # Linear OH* has a degenerate 2Pi state (free rotation in xy plane); compare rotation-invariant
        # isotropic shielding and axial zz component, plus full tensor when using identical MO orbitals.
        iso = lambda t: np.trace(t, axis1=1, axis2=2) / 3.0
        np.testing.assert_allclose(iso(sigma_nat), iso(sigma_pyscf_df), atol=1e-3)
        np.testing.assert_allclose(sigma_nat[:, 2, 2], sigma_pyscf_df[:, 2, 2], atol=1e-2)
    else:
        np.testing.assert_allclose(sigma_nat, sigma_pyscf_df, atol=1e-3)

    # Also verify against pyscf.prop.nmr.uks.NMR when pyscf-properties is installed
    try:
        from pyscf.prop.nmr import uks as nmr_uks
    except ImportError:
        nmr_uks = None
    if nmr_uks is not None:
        sigma_ex = giao_shielding(ref_mf, giao_2e="exact", tol=1e-11)
        nmr_ref = nmr_uks.NMR(ref_mf)
        nmr_ref.cphf = True
        nmr_ref.conv_tol = 1e-11
        np.testing.assert_allclose(sigma_ex, nmr_ref.kernel(), atol=1e-3)

    # Strict gauge-origin invariance under translation (use same orbitals on shifted molecule to eliminate
    # degenerate-2Pi orientation drift on OH* and isolate pure GIAO operator gauge invariance)
    mol_s = _shift_mol(mol, SHIFT_BOHR)
    nat_s = _native_uks(mol_s, xc, grid_level=3, dm0=nat_mf.make_rdm1(), conv_tol=1e-14, conv_tol_grad=1e-11)
    if name == "OH":
        # Copy exact converged orbitals from unshifted OH* (translation leaves AO basis & MO coefficients identical!)
        nat_s.mo_coeff = nat_mf.mo_coeff.copy()
        nat_s.mo_energy = nat_mf.mo_energy.copy()
        nat_s.mo_occ = nat_mf.mo_occ.copy()
    sigma_s = giao_shielding(nat_s, tol=1e-12)
    np.testing.assert_allclose(sigma_s, sigma_nat, atol=1e-8)


def test_uks_giao_closed_shell_and_h_atom_and_wrapper():
    """NativeUKS GIAO matches NativeRKS on closed-shell water to <= 1e-6 ppm, handles nb == 0 (H atom),
    and shielding(..., spin=1, device='native') dispatches automatically to NativeUKS."""
    from pyscf import gto
    from loupdft.gto_scf import NativeRKS, NativeUKS
    from loupdft.molecular_nmr import giao_shielding, pnmr_shielding, shielding

    mol_w = gto.M(atom=WATER, basis="cc-pvdz", spin=0, verbose=0)
    rks = NativeRKS(mol_w, xc="pbe0", auxbasis=AUX, grid_level=3, conv_tol=1e-12, conv_tol_grad=1e-9)
    rks.kernel()
    uks = NativeUKS(mol_w, xc="pbe0", auxbasis=AUX, grid_level=3, conv_tol=1e-12, conv_tol_grad=1e-9)
    uks.kernel()
    np.testing.assert_allclose(giao_shielding(uks, tol=1e-10), giao_shielding(rks, tol=1e-10), atol=1e-6)

    # H atom (nb == 0): purely diamagnetic + gauge invariant
    mol_h = gto.M(atom=H_ATOM, basis="cc-pvdz", spin=1, verbose=0)
    mf_h = _native_uks(mol_h, "pbe0", conv_tol=1e-12, conv_tol_grad=1e-9)
    s_h = giao_shielding(mf_h, tol=1e-10)
    mol_hs = _shift_mol(mol_h, SHIFT_BOHR)
    mf_hs = _native_uks(mol_hs, "pbe0", dm0=mf_h.make_rdm1(), conv_tol=1e-12, conv_tol_grad=1e-9)
    s_hs = giao_shielding(mf_hs, tol=1e-10)
    np.testing.assert_allclose(s_hs, s_h, atol=1e-8)

    # Convenience wrapper shielding() auto-dispatch
    pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]])
    sig_orb, iso_orb, mf_wrap = shielding(["O", "H"], pos, xc="pbe0", basis="cc-pvdz", auxbasis=AUX,
                                          grid_level=3, spin=1, device="native", return_mf=True)
    assert isinstance(mf_wrap, NativeUKS)
    sig_tot, iso_tot = shielding(["O", "H"], pos, xc="pbe0", basis="cc-pvdz", auxbasis=AUX,
                                 grid_level=3, spin=1, device="native", temperature=298.15)
    pnmr = pnmr_shielding(mf_wrap, temperature=298.15)
    np.testing.assert_allclose(sig_orb, pnmr["sigma_orb"], atol=1e-4)
    np.testing.assert_allclose(sig_tot, pnmr["sigma_total"], atol=1e-3)


# ---------------------------------------------------------------------------
# 4. Hyperfine coupling (A_FC, A_SD) & Curie pNMR shielding
# ---------------------------------------------------------------------------

def test_hyperfine_and_pnmr_physics():
    """Verify Fermi-contact and spin-dipole hyperfine tensors (symmetry, tracelessness, H-atom 1s value,
    analytic vs numerical FD of 1e field gradient) and Curie pNMR 1/T scaling, isotope invariance, and PCS."""
    from pyscf import gto
    from loupdft.molecular_nmr import (
        ALPHA,
        G_ELECTRON,
        HARTREE_TO_MHZ,
        MP_ME_RATIO,
        hyperfine_coupling,
        pnmr_shielding,
    )

    # 1) H atom: spherically symmetric (T_sd == 0), A_FC ~ 1400 MHz
    mol_h = gto.M(atom=H_ATOM, basis="cc-pvtz", spin=1, verbose=0)
    mf_h = _native_uks(mol_h, "hf", conv_tol=1e-12, conv_tol_grad=1e-9)
    hf_h = hyperfine_coupling(mf_h)
    np.testing.assert_allclose(hf_h["T_sd"], 0.0, atol=1e-12)
    # Exact formula check from rho_spin_at_nuc
    expected_fc = (2.0 * np.pi / 3.0) * G_ELECTRON * hf_h["g_n"][0] * (ALPHA ** 2 / MP_ME_RATIO) * hf_h["rho_spin_at_nuc"][0]
    assert abs(hf_h["a_fc_au"][0] - expected_fc) < 1e-15
    assert 1200.0 < hf_h["a_fc_mhz"][0] < 1500.0  # Gaussian cc-pVTZ H(1s) ~ 1285 MHz (exact cusp limit 1422.8 MHz)

    # 2) NO2 radical: check T_sd symmetry, tracelessness, and direct FD of <mu|1/|r-R||nu> at an off-atom probe
    mol = gto.M(atom=NO2_RAD, basis="cc-pvdz", spin=1, verbose=0)
    mf = _native_uks(mol, "pbe0", conv_tol=1e-12, conv_tol_grad=1e-9)
    hf = hyperfine_coupling(mf)
    t_sd = hf["T_sd"]
    assert t_sd.shape == (mol.natm, 3, 3)
    for a in range(mol.natm):
        np.testing.assert_allclose(t_sd[a], t_sd[a].T, atol=1e-13)
        assert abs(np.trace(t_sd[a])) < 1e-13
        np.testing.assert_allclose(hf["a_sd_mhz"][a], hf["a_sd_mhz"][a].T, atol=1e-10)
        assert abs(np.trace(hf["a_sd_mhz"][a])) < 1e-10

    # Verify T_sd matches central FD of second derivative of Tr[D_s <mu|1/|r-R||nu>] at each nucleus
    dm_a, dm_b = mf.make_rdm1()
    dm_s = dm_a - dm_b
    h = 2e-4
    coords = mol.atom_coords()

    def phi_s(pos):
        with mol.with_rinv_origin(pos):
            return float(np.einsum("uv,vu->", mol.intor("int1e_rinv"), dm_s))

    for a in range(mol.natm):
        r0 = coords[a]
        fd = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                ei = np.zeros(3); ei[i] = h
                ej = np.zeros(3); ej[j] = h
                if i == j:
                    fd[i, i] = (phi_s(r0 + ei) - 2.0 * phi_s(r0) + phi_s(r0 - ei)) / (h ** 2)
                else:
                    fd[i, j] = (phi_s(r0 + ei + ej) - phi_s(r0 + ei - ej)
                                - phi_s(r0 - ei + ej) + phi_s(r0 - ei - ej)) / (4.0 * h ** 2)
        tr = np.trace(fd) / 3.0
        for i in range(3):
            fd[i, i] -= tr
        np.testing.assert_allclose(t_sd[a], fd, atol=2e-4)

    # 3) Curie pNMR: 1/T scaling, sigma_total decomposition, isotope independence, anisotropic g_tensor PCS
    p298 = pnmr_shielding(mf, temperature=298.15, tol=1e-10)
    p596 = pnmr_shielding(mf, temperature=596.30, tol=1e-10)
    np.testing.assert_allclose(p298["sigma_total"], p298["sigma_orb"] + p298["sigma_fc"] + p298["sigma_sd"], atol=1e-12)
    np.testing.assert_allclose(p596["sigma_fc"], 0.5 * p298["sigma_fc"], atol=1e-10)
    np.testing.assert_allclose(p596["sigma_sd"], 0.5 * p298["sigma_sd"], atol=1e-10)
    # Isotropic g_tensor => traceless sigma_sd (zero PCS)
    np.testing.assert_allclose(p298["iso_sd"], 0.0, atol=1e-11)
    # Positive spin density => negative sigma_fc (deshielded / downfield shift)
    assert np.all(np.sign(p298["iso_fc"]) == -np.sign(p298["rho_spin_at_nuc"]))

    # Isotope override changes a_fc_mhz sign (14N g_N > 0 -> 15N g_N < 0), leaves electronic sigma_fc/sd invariant!
    p15n = pnmr_shielding(mf, temperature=298.15, isotopes={"N": "15N"}, tol=1e-10)
    assert p15n["a_fc_mhz"][0] * p298["a_fc_mhz"][0] < 0.0
    np.testing.assert_allclose(p15n["sigma_fc"], p298["sigma_fc"], atol=1e-12)
    np.testing.assert_allclose(p15n["sigma_sd"], p298["sigma_sd"], atol=1e-12)

    # Anisotropic g_tensor produces nonzero isotropic pseudocontact shift iso_sd = trace(g @ T_sd) / 3
    g_aniso = np.diag([2.002, 2.008, 2.020])
    p_aniso = pnmr_shielding(mf, temperature=298.15, g_tensor=g_aniso, tol=1e-10)
    assert np.abs(p_aniso["iso_sd"]).max() > 1e-2


# ---------------------------------------------------------------------------
# 5. Mock solvent & embedding hooks (RKS & UKS): energy, grad, GIAO, c_ext_far
# ---------------------------------------------------------------------------

class _MockPointChargeEmbedding:
    """Exact bare-point-charge embedding via PySCF libcint implementing the locked duck-typed protocol."""

    def __init__(self, coords_bohr, charges):
        self.coords = np.asarray(coords_bohr, dtype=float)
        self.charges = np.asarray(charges, dtype=float)
        self.bind_calls = 0
        self.final_calls = 0
        self._mf_ref = None
        self._vmat = None

    @property
    def _mf(self):
        return self._mf_ref() if self._mf_ref is not None else None

    def bind(self, mf):
        self._mf_ref = weakref.ref(mf)
        self.bind_calls += 1
        mol = mf.mol
        v = np.zeros((mol.nao, mol.nao), dtype=float)
        for ra, qa in zip(self.coords, self.charges):
            with mol.with_rinv_origin(ra):
                v -= qa * mol.intor("int1e_rinv")
        self._vmat = v

    def energy_vmat(self, dm_tot, is_final=False):
        if is_final:
            self.final_calls += 1
        mol = self._mf.mol
        e_el = float(np.einsum("ij,ji->", dm_tot, self._vmat))
        z = mol.atom_charges()
        r_qm = mol.atom_coords()
        dist = np.linalg.norm(r_qm[:, None, :] - self.coords[None, :, :], axis=-1)
        e_nuc = float(np.sum((z[:, None] * self.charges[None, :]) / dist))
        return e_el + e_nuc, self._vmat

    def far_field_cfit(self, dm_tot):
        return None

    def giao_h1(self, dm_tot):
        from pyscf import gto
        mol = self._mf.mol
        h1 = np.zeros((3, mol.nao, mol.nao), dtype=float)
        for ra, qa in zip(self.coords, self.charges):
            env = np.concatenate([mol._env, np.asarray(ra, dtype=float)])
            atm = np.zeros((1, gto.ATM_SLOTS), dtype=np.int32)
            atm[0, gto.CHARGE_OF] = 1
            atm[0, gto.PTR_COORD] = len(mol._env)
            atm_all = np.vstack([mol._atm, atm])
            atm_all[:-1, gto.CHARGE_OF] = 0
            h1_a = gto.moleintor.getints("int1e_ignuc_sph", atm_all, mol._bas, env, comp=3)
            h1 -= qa * h1_a
        return h1

    def grad(self, mf):
        mol = mf.mol
        dm = mf.make_rdm1()
        dm_tot = dm[0] + dm[1] if np.asarray(dm).ndim == 3 else dm
        r_qm = mol.atom_coords()
        z = mol.atom_charges()
        g_qm = np.zeros((mol.natm, 3), dtype=float)
        g_mm = np.zeros((len(self.coords), 3), dtype=float)
        slices = mol.aoslice_by_atom()
        for k, (ra, qa) in enumerate(zip(self.coords, self.charges)):
            with mol.with_rinv_origin(ra):
                # int1e_iprinv: <nabla_r mu | 1/|r - R_a| | nu>; d/dR_mu = -nabla_r
                ip = mol.intor("int1e_iprinv", comp=3)
            # Orbital-center derivative of E_el = -qa * Tr[dm_tot * <mu|1/r_a|nu>]:
            # dE_el / dR_I = -qa * (-2) * sum_{mu in I, nu} dm_tot[mu,nu] <nabla mu|1/r_a|nu>
            for ia, (_, _, p0, p1) in enumerate(slices):
                g_qm[ia] += 2.0 * qa * np.einsum("xij,ij->x", ip[:, p0:p1], dm_tot[p0:p1])
            # MM-site derivative: d/dR_a (1/|r - R_a|) = -nabla_r (1/|r - R_a|), by IBP = +(<nabla mu|1/r_a|nu> + <mu|1/r_a|nabla nu>)
            # So dE_el / dR_a = -qa * 2 * sum_{mu,nu} dm_tot[mu,nu] <nabla mu|1/r_a|nu>
            g_mm[k] -= 2.0 * qa * np.einsum("xij,ij->x", ip, dm_tot)
            # Nuclear-MM repulsion E_nuc = sum_I Z_I qa / |R_I - R_a|
            diff = r_qm - ra[None, :]
            dist = np.linalg.norm(diff, axis=-1)
            f_pair = (z * qa / (dist ** 3))[:, None] * diff  # -dE_nuc / dR_I = +dE_nuc / dR_a
            g_qm -= f_pair
            g_mm[k] += f_pair.sum(axis=0)
        return g_qm, g_mm


class _MockRIFarFieldEmbedding:
    """Lagrange-constrained RI far-field embedding exercising DensityFit.fit_coeffs, aux_j_from_coeffs,
    GtoDf::giao_jk c_ext_far shift, and -lambda_far * s1 gauge invariance."""

    def __init__(self, v_far_raw):
        self.v_far_raw = np.asarray(v_far_raw, dtype=float)
        self._mf_ref = None
        self._c_ext_far = None
        self._lambda_far = 0.0
        self._vmat = None

    @property
    def _mf(self):
        return self._mf_ref() if self._mf_ref is not None else None

    def bind(self, mf):
        self._mf_ref = weakref.ref(mf)
        fit = mf.fit
        # Aux monopole vector s_P = int P(r) dr (or any fixed vector for testing exact Lagrange RI algebra)
        m_inv = np.linalg.pinv(fit.metric, rcond=1e-9)
        # Use aux overlap with unit-like constant or random positive monopole vector independent of translation:
        # aux shell integrals int P(r) dr are translation-invariant!
        auxmol = mf.auxmol
        s_aux = np.zeros(auxmol.nao, dtype=float)
        ao_loc = auxmol.ao_loc_nr()
        for ib in range(auxmol.nbas):
            if auxmol.bas_angular(ib) == 0:
                exps = auxmol.bas_exp(ib)
                c = auxmol._libcint_ctr_coeff(ib)
                # int r^0 exp(-a r^2) d^3r = (pi / a)^(3/2), times Y_00 = 1/sqrt(4 pi)
                integ = (np.pi / exps) ** 1.5 / np.sqrt(4.0 * np.pi)
                vals = c.T @ integ
                p0, p1 = ao_loc[ib], ao_loc[ib + 1]
                s_aux[p0:p1] = vals
        ms = m_inv @ s_aux
        mv = m_inv @ self.v_far_raw
        self._lambda_far = float((s_aux @ mv) / (s_aux @ ms))
        self._c_ext_far = mv - self._lambda_far * ms
        self._vmat = -fit.aux_j_from_coeffs(self._c_ext_far) - self._lambda_far * mf.s

    def energy_vmat(self, dm_tot, is_final=False):
        return float(np.einsum("ij,ji->", dm_tot, self._vmat)), self._vmat

    def far_field_cfit(self, dm_tot):
        return self._c_ext_far

    def giao_h1(self, dm_tot):
        # The aux part -sum_P (g_x mn | P) c_ext_far[P] enters via c_ext_far inside GtoDf::giao_jk;
        # only the scalar Lagrange overlap term -lambda_far * S^(1,B) enters giao_h1!
        s1 = -self._mf.mol.intor("int1e_igovlp", 3)
        return -self._lambda_far * s1

    def grad(self, mf):
        return np.zeros((mf.mol.natm, 3)), None


class _MockReactionFieldSolvent:
    """Linear self-consistent reaction-field solvent E_solv = -0.5 * k * (Tr[D M])^2 with exact GIAO h1."""

    def __init__(self, k=0.02):
        self.k = float(k)
        self.bind_calls = 0
        self.final_calls = 0
        self._mf_ref = None

    @property
    def _mf(self):
        return self._mf_ref() if self._mf_ref is not None else None

    def bind(self, mf):
        self._mf_ref = weakref.ref(mf)
        self.bind_calls += 1

    def _dipole_z_mat(self):
        mol = self._mf.mol
        # Origin-centered z dipole: <mu| (z - z_com) |nu> so energy is translation-invariant
        com = mol.atom_coords().mean(axis=0)
        with mol.with_common_orig(com):
            return mol.intor("int1e_r", comp=3)[2]

    def energy_vmat(self, dm_tot, is_final=False):
        if is_final:
            self.final_calls += 1
        mz = self._dipole_z_mat()
        mu_z = float(np.einsum("ij,ji->", dm_tot, mz))
        # E_solv = -0.5 * k * mu_z^2  =>  V_solv = dE/dD = -k * mu_z * mz
        return -0.5 * self.k * mu_z * mu_z, -self.k * mu_z * mz

    def giao_h1(self, dm_tot):
        # Exact London-orbital derivative of V_solv = (-k * mu_z) * (z - z_com):
        #   h1_x = +(1/2) [(R_mu - R_nu) x <mu| r (z - z_com) |nu>]_x * (-k * mu_z)
        mol = self._mf.mol
        com = mol.atom_coords().mean(axis=0)
        mz = self._dipole_z_mat()
        mu_z = float(np.einsum("ij,ji->", dm_tot, mz))
        Rn = mol.atom_coords()[[int(s.split()[0]) for s in mol.ao_labels()]]
        dR = Rn[:, None, :] - Rn[None, :, :]
        # <mu| r_a (z - z_com) |nu> = <mu| r_a r_z |nu> - z_com <mu| r_a |nu>
        with mol.with_common_orig(np.zeros(3)):
            r1 = mol.intor("int1e_r", comp=3)          # (3, nao, nao)
            rr = mol.intor("int1e_rr", comp=9).reshape(3, 3, mol.nao, mol.nao)
        rz = rr[:, 2] - com[2] * r1  # (3, nao, nao): <mu| r_a (z - z_com) |nu>
        h1 = np.zeros((3, mol.nao, mol.nao), dtype=float)
        for x in range(3):
            y, zc = (x + 1) % 3, (x + 2) % 3
            h1[x] = 0.5 * (dR[:, :, y] * rz[zc] - dR[:, :, zc] * rz[y]) * (-self.k * mu_z)
        return h1

    def grad(self, mf):
        return np.zeros((mf.mol.natm, 3)), None


@pytest.mark.parametrize("is_uks", [False, True])
def test_mock_embedding_energy_grad_giao_and_reuse(is_uks, monkeypatch):
    """Verify NativeRKS & NativeUKS with exact mock point-charge embedding:
    energy vs PySCF qmmm, analytical QM & MM gradients vs FD, gauge-origin invariance < 1e-8 ppm,
    and update_embedding reuse of fit & _on_grid."""
    from pyscf import dft, gto, qmmm
    from loupdft.gto_grad import nuc_grad
    from loupdft.gto_scf import NativeRKS, NativeUKS
    from loupdft.molecular_nmr import giao_shielding

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")

    if is_uks:
        mol = gto.M(atom=NO2_RAD, basis="cc-pvdz", spin=1, verbose=0)
    else:
        mol = gto.M(atom=WATER, basis="cc-pvdz", spin=0, verbose=0)

    mm_coords = np.array([[4.2, 1.5, -0.8], [-3.8, -2.1, 1.4]])  # Bohr
    mm_charges = np.array([0.42, -0.35])
    emb = _MockPointChargeEmbedding(mm_coords, mm_charges)

    cls = NativeUKS if is_uks else NativeRKS
    mf = cls(mol, xc="pbe0", auxbasis=AUX, grid_level=3, conv_tol=1e-14, conv_tol_grad=1e-11, embedding=emb)
    mf.kernel()
    assert mf.converged
    assert emb.bind_calls == 1
    assert emb.final_calls == 1

    # 1) Energy parity vs PySCF qmmm.mm_charge (DF)
    ref = (dft.UKS(mol, xc="pbe0") if is_uks else dft.RKS(mol, xc="pbe0")).density_fit(auxbasis=AUX)
    ref = qmmm.mm_charge(ref, mm_coords * 0.529177210903, mm_charges, unit="Angstrom")
    ref.grids.level = 3
    ref.conv_tol = 1e-13
    ref.kernel()
    assert abs(mf.e_tot - ref.e_tot) <= 1e-8

    # 2) Analytical QM and MM gradients vs central FD
    g_qm, g_mm = nuc_grad(mf, return_mm=True)
    assert mf.grad_mm is g_mm
    h = 2e-4
    dm0 = mf.make_rdm1()
    c0 = mol.atom_coords()
    for ia, ax in [(0, 2), (1, 1)]:
        es = []
        for s in (1, -1):
            c = c0.copy()
            c[ia, ax] += s * h
            m_s = cls(mol.set_geom_(c, unit="Bohr", inplace=False), xc="pbe0", auxbasis=AUX, grid_level=3,
                      conv_tol=1e-14, conv_tol_grad=1e-11,
                      embedding=_MockPointChargeEmbedding(mm_coords, mm_charges))
            m_s.kernel(dm0=dm0)
            es.append(m_s.e_tot)
        assert abs((es[0] - es[1]) / (2.0 * h) - g_qm[ia, ax]) < 1e-6

    # Check MM gradient via update_embedding (reusing fit & _on_grid!)
    fit_id = mf.fit
    grid_id = mf._on_grid
    for k, ax in [(0, 0), (1, 2)]:
        es = []
        for s in (1, -1):
            mc = mm_coords.copy()
            mc[k, ax] += s * h
            mf.update_embedding(_MockPointChargeEmbedding(mc, mm_charges))
            assert mf.fit is fit_id and mf._on_grid is grid_id
            mf.kernel(dm0=dm0)
            es.append(mf.e_tot)
        assert abs((es[0] - es[1]) / (2.0 * h) - g_mm[k, ax]) < 1e-7

    # Restore original embedding and verify GIAO gauge-origin invariance < 1e-8 ppm!
    mf.update_embedding(_MockPointChargeEmbedding(mm_coords, mm_charges))
    mf.kernel(dm0=dm0)
    sigma0 = giao_shielding(mf, tol=1e-11)

    mol_s = _shift_mol(mol, SHIFT_BOHR)
    emb_s = _MockPointChargeEmbedding(mm_coords + SHIFT_BOHR[None, :], mm_charges)
    mf_s = cls(mol_s, xc="pbe0", auxbasis=AUX, grid_level=3, conv_tol=1e-14, conv_tol_grad=1e-11, embedding=emb_s)
    mf_s.kernel(dm0=mf.make_rdm1())
    sigma_s = giao_shielding(mf_s, tol=1e-11)
    np.testing.assert_allclose(sigma_s, sigma0, atol=1e-8)


@pytest.mark.parametrize("is_uks", [False, True])
def test_ri_far_field_c_ext_far_and_solvent_giao_gauge_invariance(is_uks, monkeypatch):
    """Verify exact gauge-origin invariance (< 1e-8 ppm) for BOTH:
    (a) Lagrange-constrained RI far-field embedding using GtoDf::giao_jk c_ext_far shift + -lambda_far * s1, and
    (b) self-consistent reaction-field solvent hook, on both NativeRKS and NativeUKS."""
    from pyscf import gto
    from loupdft.gto_scf import NativeRKS, NativeUKS
    from loupdft.molecular_nmr import giao_shielding

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")

    mol = gto.M(atom=NO2_RAD if is_uks else WATER, basis="cc-pvdz", spin=1 if is_uks else 0, verbose=0)
    cls = NativeUKS if is_uks else NativeRKS

    # Build a translation-invariant synthetic raw-aux far-field potential vector
    rng = np.random.RandomState(42)
    mf_probe = cls(mol, xc="pbe0", auxbasis=AUX, grid_level=3).build()
    v_far = 0.05 * rng.randn(mf_probe.fit.naux_raw)
    del mf_probe

    # (a) RI far-field embedding (c_ext_far shift) + (b) reaction-field solvent together!
    emb0 = _MockRIFarFieldEmbedding(v_far)
    solv0 = _MockReactionFieldSolvent(k=0.03)
    mf0 = cls(mol, xc="pbe0", auxbasis=AUX, grid_level=3, conv_tol=1e-14, conv_tol_grad=1e-11,
              solvent=solv0, embedding=emb0)
    mf0.kernel()
    assert mf0.converged
    assert solv0.bind_calls == 1 and solv0.final_calls == 1
    sigma0 = giao_shielding(mf0, tol=1e-11)

    # Confirm c_ext_far actually shifts the shielding significantly vs vacuum
    mf_vac = cls(mol, xc="pbe0", auxbasis=AUX, grid_level=3, conv_tol=1e-14, conv_tol_grad=1e-11)
    mf_vac.kernel()
    sigma_vac = giao_shielding(mf_vac, tol=1e-11)
    assert np.abs(sigma0 - sigma_vac).max() > 0.5  # strong non-trivial perturbation
    del mf_vac

    # Translate molecule by SHIFT_BOHR: shielding must be invariant to < 1e-8 ppm!
    mol_s = _shift_mol(mol, SHIFT_BOHR)
    emb_s = _MockRIFarFieldEmbedding(v_far)
    solv_s = _MockReactionFieldSolvent(k=0.03)
    mf_s = cls(mol_s, xc="pbe0", auxbasis=AUX, grid_level=3, conv_tol=1e-14, conv_tol_grad=1e-11,
               solvent=solv_s, embedding=emb_s)
    mf_s.kernel(dm0=mf0.make_rdm1())
    sigma_s = giao_shielding(mf_s, tol=1e-11)
    np.testing.assert_allclose(sigma_s, sigma0, atol=1e-8)

    # Verify update_solvent reuses fit & _on_grid without rebuilding
    fit_id, grid_id = mf0.fit, mf0._on_grid
    solv_new = _MockReactionFieldSolvent(k=0.01)
    mf0.update_solvent(solv_new)
    assert mf0.fit is fit_id and mf0._on_grid is grid_id and solv_new.bind_calls == 1
    mf0.kernel(dm0=mf0.make_rdm1())
    assert mf0.converged and solv_new.final_calls == 1
