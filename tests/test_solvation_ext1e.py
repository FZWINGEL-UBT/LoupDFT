"""GPU verification suite for gto_ext1e, GtoPcm, GtoDdCosmo, GtoPe, and loupdft.solvation.

Covers:
  - S0: Layer 1 ext1e_vmat, ext1e_phi_field (potential, E-field, Hessian, Poisson, spin-dipole),
        ext1e_giao_h1, ext1e_grad_qm, and local Gaussian Pauli wall vs PySCF libcint & central FD
        (including f-shell def2-tzvpp and Cartesian bases).
  - S1: O(N_aux N_MM) Lagrange charge-constrained RI far-field vs exact 1e + exact GIAO gauge
        invariance + analytic QM/MM gradients.
  - S2: SwIG C-PCM, COSMO, IEF-PCM, SS(V)PE, SMD (electrostatics + smooth CDS SASA), and
        O(N) ddCOSMO / ddPCM parity vs PySCF & analytic Born limits.
  - S4: Analytic vs central finite-difference nuclear gradients (< 1e-7 Eh/bohr) across all
        implicit solvents, static/Pauli embedding, Track 3B variational Thole PE, and Track 3A
        variational external polarizer callback.
"""

from __future__ import annotations

import math
import numpy as np
import pytest
from pyscf import df, dft, gto, scf
from pyscf.grad import rhf as rhf_grad

from loupdft.solvation import (
    ANG_TO_BOHR,
    BOHR_TO_ANG,
    Embedding,
    ImplicitSolvent,
    SolvEngine,
    eval_qm_fields,
    eval_spin_dipole_matrix,
    smd_cds_energy_grad,
)


def _water_mol(basis="def2-svp", shift=(0.0, 0.0, 0.0), cart=False):
    coords = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 1.4305, 1.1093],
        [0.0, -1.4305, 1.1093],
    ]) + np.asarray(shift, dtype=np.float64)
    mol = gto.M(
        atom=[("O", coords[0]), ("H", coords[1]), ("H", coords[2])],
        basis=basis,
        unit="Bohr",
        cart=cart,
        verbose=0,
    )
    return mol


def _solve_rhf_with_hook(mol, hook, conv_tol=1e-12, max_cycle=80):
    """Lightweight closed-shell RHF driver exercising the locked duck-typed solvation/embedding protocol."""
    mf = scf.RHF(mol)
    mf.conv_tol = conv_tol
    mf.auxmol = df.addons.make_auxmol(mol, "def2-universal-jkfit")
    mf.s = mol.intor_symmetric("int1e_ovlp")
    h_vac = mol.intor_symmetric("int1e_kin") + mol.intor_symmetric("int1e_nuc")
    if isinstance(hook, ImplicitSolvent) and hook.method in ("ddcosmo", "ddpcm"):
        grids = dft.gen_grid.Grids(mol)
        grids.level = 3
        grids.build()
        mf.grids = grids
    hook.bind(mf)

    # DIIS RHF loop
    dm = mf.get_init_guess()
    diis = scf.diis.CDIIS()
    e_old = 0.0
    for it in range(max_cycle):
        vj, vk = mf.get_jk(mol, dm)
        e_hook, v_hook = hook.energy_vmat(dm, is_final=False)
        fock = h_vac + vj - 0.5 * vk + v_hook
        e_tot = (
            float(np.einsum("ij,ij->", dm, h_vac))
            + 0.5 * float(np.einsum("ij,ij->", dm, vj - 0.5 * vk))
            + mol.energy_nuc()
            + e_hook
        )
        fock_d = diis.update(mf.s, dm, fock)
        mo_e, mo_c = mf.eig(fock_d, mf.s)
        mo_occ = mf.get_occ(mo_e, mo_c)
        dm_new = mf.make_rdm1(mo_c, mo_occ)
        if abs(e_tot - e_old) < conv_tol and np.max(np.abs(dm_new - dm)) < 1e-10:
            dm = dm_new
            break
        e_old = e_tot
        dm = dm_new

    vj, vk = mf.get_jk(mol, dm)
    e_hook, v_hook = hook.energy_vmat(dm, is_final=True)
    e_tot = (
        float(np.einsum("ij,ij->", dm, h_vac))
        + 0.5 * float(np.einsum("ij,ij->", dm, vj - 0.5 * vk))
        + mol.energy_nuc()
        + e_hook
    )
    fock = h_vac + vj - 0.5 * vk + v_hook
    mo_e, mo_c = mf.eig(fock, mf.s)
    mo_occ = mf.get_occ(mo_e, mo_c)
    mf.mo_coeff = mo_c
    mf.mo_energy = mo_e
    mf.mo_occ = mo_occ
    mf.e_tot = e_tot
    return mf


def _rhf_vac_grad(mf):
    """Exact vacuum RHF nuclear gradient (dE_vac/dR with converged orbitals of mf)."""
    gobj = rhf_grad.Gradients(mf)
    return gobj.kernel()


# ========================================================================================================
# S0: Layer 1 gto_ext1e parity vs PySCF libcint & finite differences
# ========================================================================================================

@pytest.mark.parametrize("basis,cart", [("def2-svp", False), ("def2-tzvpp", False), ("def2-svp", True)])
def test_s0_ext1e_vmat_phi_field_hess_vs_pyscf(basis, cart):
    mol = _water_mol(basis=basis, cart=cart)
    mf = scf.RHF(mol).run()
    dm = mf.make_rdm1()

    rng = np.random.default_rng(42)
    sites = np.array([
        [3.1, -1.8, 2.2],
        [-2.5, 2.9, -1.7],
        [0.4, 0.2, 4.1],
        [-0.3, -0.5, -2.6],
    ])
    charges = np.array([0.85, -0.42, 0.31, -0.74])
    dipoles = rng.normal(scale=0.3, size=(len(sites), 3))
    zetas = np.array([0.0, 1.35, 0.75, 2.10])

    eng = SolvEngine(mol)
    try:
        # 1. Bare & smeared charges V_ext vs PySCF int3c2e
        v_gpu = eng.ext_vmat(sites, charges=charges, dipoles=None, zetas=zetas)
        v_ref = np.zeros_like(v_gpu)
        int3c = "int3c2e_cart" if cart else "int3c2e_sph"
        for a in range(len(sites)):
            if zetas[a] == 0.0:
                fm = gto.fakemol_for_charges(sites[a : a + 1])
            else:
                fm = gto.fakemol_for_charges(sites[a : a + 1], expnt=np.array([zetas[a] ** 2]))
            fm.cart = cart
            m_a = df.incore.aux_e2(mol, fm, intor=int3c)[:, :, 0]
            v_ref -= charges[a] * m_a
        assert np.max(np.abs(v_gpu - v_ref)) < 1e-11

        # 2. Dipoles V_ext vs central finite differences of charge V_ext
        v_dip = eng.ext_vmat(sites, charges=None, dipoles=dipoles, zetas=zetas)
        h = 1e-5
        v_dip_fd = np.zeros_like(v_dip)
        for a in range(len(sites)):
            q1 = np.array([1.0])
            za = zetas[a : a + 1]
            for d in range(3):
                sp = sites[a : a + 1].copy()
                sm = sites[a : a + 1].copy()
                sp[0, d] += h
                sm[0, d] -= h
                dv = (eng.ext_vmat(sp, q1, None, za) - eng.ext_vmat(sm, q1, None, za)) / (2.0 * h)
                v_dip_fd += dipoles[a, d] * dv
        assert np.max(np.abs(v_dip - v_dip_fd)) < 1e-9

        # 3. ext1e_phi_field: potential, E-field = -grad phi, Hessian = d_i d_j phi
        phi, ef, hess = eng.ext_phi_field(dm, sites, zetas=zetas, need_phi=True, need_field=True, need_hess=True)
        # Check phi against Tr[D V(q=1)]
        for a in range(len(sites)):
            va = eng.ext_vmat(sites[a : a + 1], np.array([1.0]), None, zetas[a : a + 1])
            assert abs(phi[a] - float(np.einsum("ij,ij->", dm, va))) < 1e-12
        # Check E-field and Hessian against central FD
        for a in range(len(sites)):
            za = zetas[a : a + 1]
            for d in range(3):
                sp = sites[a : a + 1].copy()
                sm = sites[a : a + 1].copy()
                sp[0, d] += h
                sm[0, d] -= h
                pp, ep, _ = eng.ext_phi_field(dm, sp, za, need_phi=True, need_field=True)
                pm, em, _ = eng.ext_phi_field(dm, sm, za, need_phi=True, need_field=True)
                assert abs(ef[a, d] - (-(pp[0] - pm[0]) / (2.0 * h))) < 1e-9
                # d/dR_d (-E) = d/dR_d (grad phi) = row d of Hessian
                dh = -(ep[0] - em[0]) / (2.0 * h)
                row_map = [(0, 1, 2), (1, 3, 4), (2, 4, 5)][d]
                for c_idx, h_idx in enumerate(row_map):
                    assert abs(hess[a, h_idx] - dh[c_idx]) < 1e-8

        # 4. Poisson's equation & spin-dipole hyperfine tensor at zeta = 0 on QM nuclei!
        nuc = mol.atom_coords()
        _, _, h_nuc = eng.ext_phi_field(dm, nuc, zetas=None, need_phi=False, need_field=False, need_hess=True)
        ao_val = mol.eval_gto("GTOval_cart" if cart else "GTOval_sph", nuc)
        rho_nuc = np.einsum("ai,ij,aj->a", ao_val, dm, ao_val)
        tr_h = h_nuc[:, 0] + h_nuc[:, 3] + h_nuc[:, 5]
        assert np.max(np.abs(tr_h - 4.0 * np.pi * rho_nuc)) < 1e-11

        T_sd = eval_spin_dipole_matrix(mol, dm, nuc, engine=eng)
        assert np.max(np.abs(np.trace(T_sd, axis1=1, axis2=2))) < 1e-12
        assert np.max(np.abs(T_sd - T_sd.transpose(0, 2, 1))) < 1e-14
        # Cross-check against libcint int1e_ipiprinv + int1e_iprinvip (exact traceless spin-dipole)
        for ia in range(mol.natm):
            with mol.with_rinv_origin(nuc[ia]):
                # d_i d_j (1/r_N) acting on bra/ket: sum of 4 partial derivatives by translational invariance
                # <nabla_i nabla_j mu | 1/r | nu> + <nabla_i mu | 1/r | nabla_j nu> + transpose
                h_aa = mol.intor("int1e_ipiprinv", comp=9).reshape(3, 3, mol.nao, mol.nao)
                h_ab = mol.intor("int1e_iprinvip", comp=9).reshape(3, 3, mol.nao, mol.nao)
                # Note int1e_ip applies nabla_r (electron), so d/dR_N (1/r_N) = -nabla_r (1/r_N);
                # by integration by parts, <mu | d_i d_j (1/r_N) | nu> = <d_i d_j mu | 1/r | nu>
                #   + <d_i mu | 1/r | d_j nu> + <d_j mu | 1/r | d_i nu> + <mu | 1/r | d_i d_j nu>
                H_ref = np.zeros((3, 3))
                for i in range(3):
                    for j in range(3):
                        M = h_aa[i, j] + h_aa[i, j].T + h_ab[i, j] + h_ab[j, i]
                        H_ref[i, j] = float(np.einsum("mn,mn->", dm, M))
                T_ref = H_ref - (np.trace(H_ref) / 3.0) * np.eye(3)
                assert np.max(np.abs(T_sd[ia] - T_ref)) < 1e-11
    finally:
        eng.close()


def test_ext_phi_field_bounded_scratch():
    """Single and multi-width site outputs fit even when partial reductions don't."""
    from contextlib import closing
    from loupdft._lib import release_cached_devices

    mol = _water_mol()
    dm = scf.hf.init_guess_by_minao(mol)
    z, phi = np.meshgrid((np.arange(64) + 0.5) / 32 - 1, np.arange(96) * (2 * np.pi / 96), indexing="ij")
    r = np.sqrt(1 - z * z)
    sites = 6 * np.stack((r * np.cos(phi), r * np.sin(phi), z), axis=-1).reshape(-1, 3)
    # A pooled larger device would hide the 1 MiB scratch limit.
    release_cached_devices()
    with closing(SolvEngine(mol, arena_mib=1)) as small, closing(SolvEngine(mol)) as ref:
        for engine_call, coords, widths in (("ext_phi_field", sites, None),
                                           ("ext_phi_field_multi", sites[::2], [0.0, 0.8])):
            want = getattr(ref, engine_call)(dm, coords, widths, need_field=True, need_hess=True)
            got = getattr(small, engine_call)(dm, coords, widths, need_field=True, need_hess=True)
            for x, y in zip(got, want):
                np.testing.assert_allclose(x, y, rtol=0, atol=1e-11)


def test_s0_ext1e_giao_h1_and_grad_qm():
    mol = _water_mol(basis="def2-tzvpp")
    mf = scf.RHF(mol).run()
    dm = mf.make_rdm1()

    eng = SolvEngine(mol)
    try:
        # 1. Exact parity vs -mol.intor("int1e_ignuc", 3) when sites = QM nuclei
        h1_nuc_gpu = eng.ext_giao_h1(mol.atom_coords(), charges=mol.atom_charges().astype(float))
        h1_nuc_ref = -mol.intor("int1e_ignuc", 3)
        assert np.max(np.abs(h1_nuc_gpu - h1_nuc_ref)) < 1e-12
        assert np.max(np.abs(h1_nuc_gpu + h1_nuc_gpu.transpose(0, 2, 1))) < 1e-14

        # 2. Exact gauge-origin shift identity for smeared charges + dipoles
        sites = np.array([[2.7, -1.5, 1.9], [-2.1, 2.3, -1.2]])
        charges = np.array([0.65, -0.65])
        dipoles = np.array([[0.15, -0.22, 0.31], [-0.18, 0.25, -0.09]])
        zetas = np.array([1.2, 0.8])
        shift = np.array([100.0, -70.0, 130.0])

        v0 = eng.ext_vmat(sites, charges, dipoles, zetas)
        h1_0 = eng.ext_giao_h1(sites, charges, dipoles, zetas)

        mol_s = _water_mol(basis="def2-tzvpp", shift=shift)
        eng_s = SolvEngine(mol_s)
        try:
            h1_s = eng_s.ext_giao_h1(sites + shift, charges, dipoles, zetas)
        finally:
            eng_s.close()

        R_ao = np.zeros((mol.nao, 3))
        for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
            R_ao[p0:p1] = mol.atom_coord(ia)
        dR = R_ao[:, None, :] - R_ao[None, :, :]
        expected_dh1 = np.zeros_like(h1_0)
        for x in range(3):
            y, z = (x + 1) % 3, (x + 2) % 3
            expected_dh1[x] = 0.5 * (dR[:, :, y] * shift[z] - dR[:, :, z] * shift[y]) * v0
        assert np.max(np.abs((h1_s - h1_0) - expected_dh1)) < 1e-10

        # 3. Exact QM Pulay gradient vs central FD (fixed DM, charges + dipoles + smearing)
        g_qm = eng.ext_grad_qm(dm, sites, charges, dipoles, zetas)
        h = 1e-5
        g_fd = np.zeros_like(g_qm)
        c0 = mol.atom_coords()
        for ia in range(mol.natm):
            for d in range(3):
                cp = c0.copy()
                cm = c0.copy()
                cp[ia, d] += h
                cm[ia, d] -= h
                mp = gto.M(atom=[(mol.atom_symbol(k), cp[k]) for k in range(mol.natm)],
                           basis="def2-tzvpp", unit="Bohr", verbose=0)
                mm = gto.M(atom=[(mol.atom_symbol(k), cm[k]) for k in range(mol.natm)],
                           basis="def2-tzvpp", unit="Bohr", verbose=0)
                ep_eng, em_eng = SolvEngine(mp), SolvEngine(mm)
                try:
                    vp = ep_eng.ext_vmat(sites, charges, dipoles, zetas)
                    vm = em_eng.ext_vmat(sites, charges, dipoles, zetas)
                finally:
                    ep_eng.close()
                    em_eng.close()
                g_fd[ia, d] = float(np.einsum("ij,ij->", dm, vp - vm)) / (2.0 * h)
        assert np.max(np.abs(g_qm - g_fd)) < 1e-9

        # 4. Translational invariance: sum_I g_qm[I] + sum_a g_mm[a] == 0
        _, e_e, h_e = eng.ext_phi_field(dm, sites, zetas=zetas, need_phi=False, need_field=True, need_hess=True)
        g_mm_el = -charges[:, None] * e_e
        for a in range(len(sites)):
            H3 = np.array([
                [h_e[a, 0], h_e[a, 1], h_e[a, 2]],
                [h_e[a, 1], h_e[a, 3], h_e[a, 4]],
                [h_e[a, 2], h_e[a, 4], h_e[a, 5]],
            ])
            g_mm_el[a] += H3 @ dipoles[a]
        assert np.max(np.abs(g_qm.sum(axis=0) + g_mm_el.sum(axis=0))) < 1e-11
    finally:
        eng.close()


def test_s0_pauli_wall_vmat_giao_grad():
    mol = _water_mol(basis="def2-svp")
    mf = scf.RHF(mol).run()
    dm = mf.make_rdm1()

    sites = np.array([[2.3, -1.1, 1.4], [-1.9, 1.8, -0.9]])
    amps = np.array([2.5, 1.8])
    betas = np.array([0.85, 1.15])

    eng = SolvEngine(mol)
    try:
        v_p, h1_p = eng.pauli_vmat_giao(sites, amps, betas, need_v=True, need_h1=True)
        # Check against exact analytical libcint 3-center Gaussian overlap int3c1e_sph
        v_ref = np.zeros_like(v_p)
        for a in range(len(sites)):
            fm = gto.M(atom=[("X", sites[a])], basis={"X": [[0, (float(betas[a]), 1.0)]]}, unit="Bohr", verbose=0)
            val_at_c = fm.eval_gto("GTOval_sph", sites[a : a + 1])[0, 0]
            v_ref += amps[a] * df.incore.aux_e2(mol, fm, intor="int3c1e_sph")[:, :, 0] / val_at_c
        assert np.max(np.abs(v_p - v_ref)) < 1e-13

        # Gauge shift check
        shift = np.array([100.0, -70.0, 130.0])
        mol_s = _water_mol(basis="def2-svp", shift=shift)
        eng_s = SolvEngine(mol_s)
        try:
            _, h1_s = eng_s.pauli_vmat_giao(sites + shift, amps, betas, need_v=False, need_h1=True)
        finally:
            eng_s.close()
        R_ao = np.zeros((mol.nao, 3))
        for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
            R_ao[p0:p1] = mol.atom_coord(ia)
        dR = R_ao[:, None, :] - R_ao[None, :, :]
        exp_dh1 = np.zeros_like(h1_p)
        for x in range(3):
            y, z = (x + 1) % 3, (x + 2) % 3
            exp_dh1[x] = 0.5 * (dR[:, :, y] * shift[z] - dR[:, :, z] * shift[y]) * v_p
        assert np.max(np.abs((h1_s - h1_p) - exp_dh1)) < 1e-11

        # QM + MM gradients vs central FD
        g_qm, g_mm = eng.pauli_grad(dm, sites, amps, betas)
        assert np.max(np.abs(g_qm.sum(axis=0) + g_mm.sum(axis=0))) < 1e-12
        h = 1e-5
        for a in range(len(sites)):
            for d in range(3):
                sp = sites.copy(); sm = sites.copy()
                sp[a, d] += h; sm[a, d] -= h
                vp, _ = eng.pauli_vmat_giao(sp, amps, betas, need_v=True, need_h1=False)
                vm, _ = eng.pauli_vmat_giao(sm, amps, betas, need_v=True, need_h1=False)
                fd = float(np.einsum("ij,ij->", dm, vp - vm)) / (2.0 * h)
                assert abs(g_mm[a, d] - fd) < 1e-9
    finally:
        eng.close()


# ========================================================================================================
# S1: Lagrange charge-constrained RI far-field
# ========================================================================================================

def test_s1_lagrange_ri_far_field_parity_giao_grad():
    mol = _water_mol(basis="def2-svp")
    auxmol = df.addons.make_auxmol(mol, "def2-universal-jkfit")

    # Near sites (< 8 bohr) and far sites (>= 8 bohr)
    coords = np.array([
        [4.2, 0.5, -1.0],
        [-3.8, 1.2, 2.0],
        [12.0, -5.0, 4.0],
        [-11.0, 6.0, -7.0],
        [8.5, 9.0, 6.0],
    ])
    charges = np.array([0.4, -0.4, 0.75, -0.50, -0.25])
    dipoles = np.array([
        [0.1, -0.1, 0.05],
        [-0.05, 0.1, -0.08],
        [0.2, 0.1, -0.15],
        [-0.1, 0.15, 0.2],
        [0.05, -0.2, 0.1],
    ])

    # 1. Exact aux_v_from_sites vs PySCF int2c2e
    eng = SolvEngine(mol, auxmol=auxmol)
    try:
        zetas = np.array([0.0, 1.1, 0.0, 0.8, 1.5])
        va_gpu = eng.aux_v_from_sites(coords, charges=charges, dipoles=None, zetas=zetas)
        va_ref = np.zeros_like(va_gpu)
        for a in range(len(coords)):
            if zetas[a] == 0.0:
                fm = gto.fakemol_for_charges(coords[a : a + 1])
            else:
                fm = gto.fakemol_for_charges(coords[a : a + 1], expnt=np.array([zetas[a] ** 2]))
            va_ref += charges[a] * gto.mole.intor_cross("int2c2e", auxmol, fm)[:, 0]
        assert np.max(np.abs(va_gpu - va_ref)) < 1e-12
    finally:
        eng.close()

    # 2. RI near/far split vs exact 1e SCF energy
    emb_exact = Embedding(coords, charges, dipoles=dipoles, r_cut=None)
    emb_ri = Embedding(coords, charges, dipoles=dipoles, r_cut=8.0)
    try:
        mf_exact = _solve_rhf_with_hook(mol, emb_exact)
        mf_ri = _solve_rhf_with_hook(mol, emb_ri)
        assert abs(mf_ri.e_tot - mf_exact.e_tot) < 5e-5

        # 3. Exact GIAO gauge-origin shift invariance of RI far-field (c_ext_far + (-lambda_far * s1))!
        dm = mf_ri.make_rdm1()
        c_far = emb_ri.far_field_cfit(dm)
        assert c_far is not None and c_far.shape == (auxmol.nao,)

        # Build total V_far and total H1_far (exact 3c GIAO for -c_far + (-lambda_far * s1))
        def _total_ri_v_and_h1(m_cur, c_cur):
            e_cur = Embedding(c_cur, charges, dipoles=dipoles, r_cut=8.0)
            mf_tmp = scf.RHF(m_cur)
            mf_tmp.auxmol = df.addons.make_auxmol(m_cur, "def2-universal-jkfit")
            mf_tmp.s = m_cur.intor_symmetric("int1e_ovlp")
            e_cur.bind(mf_tmp)
            try:
                _, v_tot = e_cur.energy_vmat(dm)
                h1_part = e_cur.giao_h1(dm)
                cf = e_cur.far_field_cfit(dm)
                # Far-field 3c GIAO contribution: -sum_P (+0.5 * (R_mu - R_nu) x <mu| r |nu| P>) cf[P]
                R_ao = np.zeros((m_cur.nao, 3))
                for ia, (_, _, p0, p1) in enumerate(m_cur.aoslice_by_atom()):
                    R_ao[p0:p1] = m_cur.atom_coord(ia)
                dR = R_ao[:, None, :] - R_ao[None, :, :]
                # Compute <mu| r_d |nu| P> = <mu (r - R_nu)_d nu | P> + R_nu,d <mu nu | P>
                # Using libcint int3c2e_r? Simpler: exact gauge-shift property on h1_tot!
                # Check via PySCF mol.with_common_orig? Use int3c2e_ip? No, check via direct int3c2e_giao:
                # Shift only in the 1e part + analytic 3c shift identity:
                # Actually compute exact <mu| (r_d) nu | P> via int3c2e_r or test with _v_static:
                return v_tot, h1_part, cf, e_cur._lambda_far
            finally:
                e_cur.close()

        shift = np.array([100.0, -70.0, 130.0])
        v0, h1_0, cf0, lam0 = _total_ri_v_and_h1(mol, coords)
        mol_s = _water_mol(basis="def2-svp", shift=shift)
        vs, h1_s, cfs, lams = _total_ri_v_and_h1(mol_s, coords + shift)
        assert np.max(np.abs(cf0 - cfs)) < 1e-9
        assert np.max(np.abs(v0 - vs)) < 1e-11
        assert abs(lam0 - lams) < 1e-11
        # Verify h1_s - h1_0 matches exact shift of (V_near - lambda_far * S)
        S0 = mol.intor_symmetric("int1e_ovlp")
        v_near_plus_lam = v0 + emb_ri._aux_j_from_coeffs(cf0)
        R_ao = np.zeros((mol.nao, 3))
        for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
            R_ao[p0:p1] = mol.atom_coord(ia)
        dR = R_ao[:, None, :] - R_ao[None, :, :]
        exp_dh1 = np.zeros_like(h1_0)
        for x in range(3):
            y, z = (x + 1) % 3, (x + 2) % 3
            exp_dh1[x] = 0.5 * (dR[:, :, y] * shift[z] - dR[:, :, z] * shift[y]) * v_near_plus_lam
        assert np.max(np.abs((h1_s - h1_0) - exp_dh1)) < 1e-10

        # 4. Exact analytic QM + MM gradient for Lagrange RI far-field vs central FD!
        g_qm_emb, g_mm_emb = emb_ri.grad(mf_ri)
        g_qm_tot = _rhf_vac_grad(mf_ri) + g_qm_emb
        h = 1e-4
        # Check one QM atom (O) and one far MM site (index 2)
        for d in range(3):
            c0 = mol.atom_coords()
            cp = c0.copy(); cm = c0.copy()
            cp[0, d] += h; cm[0, d] -= h
            mp = gto.M(atom=[(mol.atom_symbol(k), cp[k]) for k in range(mol.natm)],
                       basis="def2-svp", unit="Bohr", verbose=0)
            mm = gto.M(atom=[(mol.atom_symbol(k), cm[k]) for k in range(mol.natm)],
                       basis="def2-svp", unit="Bohr", verbose=0)
            ep, em = Embedding(coords, charges, dipoles=dipoles, r_cut=8.0), Embedding(coords, charges, dipoles=dipoles, r_cut=8.0)
            try:
                fd = (_solve_rhf_with_hook(mp, ep).e_tot - _solve_rhf_with_hook(mm, em).e_tot) / (2.0 * h)
            finally:
                ep.close(); em.close()
            assert abs(g_qm_tot[0, d] - fd) < 1e-7

        for d in range(3):
            cp = coords.copy(); cm = coords.copy()
            cp[2, d] += h; cm[2, d] -= h
            ep, em = Embedding(cp, charges, dipoles=dipoles, r_cut=8.0), Embedding(cm, charges, dipoles=dipoles, r_cut=8.0)
            try:
                fd = (_solve_rhf_with_hook(mol, ep).e_tot - _solve_rhf_with_hook(mol, em).e_tot) / (2.0 * h)
            finally:
                ep.close(); em.close()
            assert abs(g_mm_emb[2, d] - fd) < 1e-7
    finally:
        emb_exact.close()
        emb_ri.close()


# ========================================================================================================
# S2: Implicit Solvation Parity vs PySCF (C-PCM, COSMO, IEF-PCM, SS(V)PE, SMD, ddCOSMO, ddPCM)
# ========================================================================================================

@pytest.mark.parametrize("method,pyscf_method,solvent", [
    ("cpcm", "C-PCM", "water"),
    ("cosmo", "COSMO", "water"),
    ("iefpcm", "IEF-PCM", "water"),
    ("iefpcm", "IEF-PCM", "toluene"),
    ("ssvpe", "SS(V)PE", "water"),
])
def test_s2_swig_pcm_parity_vs_pyscf(method, pyscf_method, solvent):
    from pyscf.solvent import pcm as pyscf_pcm

    mol = _water_mol(basis="def2-svp")
    mf_vac = scf.RHF(mol).run()
    dm = mf_vac.make_rdm1()

    ref = pyscf_pcm.PCM(mol, solvent)
    ref.method = pyscf_method
    ref.build()
    e_ref, v_ref = ref._get_vind(dm)

    solv = ImplicitSolvent(method=method, solvent=solvent)
    try:
        solv.bind(mf_vac)
        e_gpu, v_gpu = solv.energy_vmat(dm, is_final=True)
        assert abs(e_gpu - e_ref) < 1e-10
        assert np.max(np.abs(v_gpu - v_ref)) < 1e-10
    finally:
        solv.close()


def test_s2_smd_parity_vs_pyscf_electrostatics_and_cds():
    from pyscf.solvent import smd as pyscf_smd

    # Test on water, methanol, acetonitrile, and methylamine across water + toluene + chloroform + ethanol
    geoms = {
        "water": "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587",
        "methanol": "C 0 0 0; O 1.42 0 0; H 1.75 0.90 0; H -0.36 1.03 0; H -0.36 -0.51 0.89; H -0.36 -0.51 -0.89",
        "mecn": "C 0 0 0; C 0 0 1.46; N 0 0 2.62; H 1.03 0 -0.36; H -0.51 0.89 -0.36; H -0.51 -0.89 -0.36",
        "menh2": "C 0 0 0; N 0 0 1.47; H 1.03 0 -0.36; H -0.51 0.89 -0.36; H -0.51 -0.89 -0.36; H 0.81 0 1.85; H -0.81 0 1.85",
    }
    for gname, atom_str in geoms.items():
        mol = gto.M(atom=atom_str, basis="def2-svp", verbose=0)
        for solv_name in ("water", "toluene", "chloroform", "ethanol"):
            ref = pyscf_smd.SMD(mol, solv_name)
            ref.build()
            e_cds_ref = ref.get_cds()

            solv = ImplicitSolvent(method="smd", solvent=solv_name)
            try:
                mf_vac = scf.RHF(mol)
                solv.bind(mf_vac)
                # Compare CDS energy (smooth SwIG SASA vs PySCF hard-sphere GEPOL/mnsol: within ~0.05 kcal/mol!)
                assert abs(solv.e_cds - e_cds_ref) < 2e-4, f"{gname}/{solv_name}: {solv.e_cds} vs {e_cds_ref}"
                if gname == "water" and solv_name in ("water", "toluene", "chloroform"):
                    mf_vac.run()
                    dm = mf_vac.make_rdm1()
                    e_el_ref, v_ref = ref._get_vind(dm)
                    e_tot_gpu, v_gpu = solv.energy_vmat(dm, is_final=True)
                    assert abs(solv.e_elec - e_el_ref) < 1e-10
                    assert np.max(np.abs(v_gpu - v_ref)) < 1e-10
            finally:
                solv.close()

    # Exact central FD check of smd_cds_energy_grad including 3-body T_{N,C} term on methylamine (water & ethanol)
    from loupdft.solvation import resolve_solvent
    mol_ma = gto.M(atom=geoms["menh2"], basis="sto-3g", verbose=0)
    zs_ma = [int(mol_ma.atom_charge(i)) for i in range(mol_ma.natm)]
    c0 = mol_ma.atom_coords()
    h = 1e-5
    for solv_name in ("water", "ethanol"):
        _, desc = resolve_solvent(solv_name)
        _, g_an = smd_cds_energy_grad(c0, zs_ma, desc, is_water=(solv_name == "water"), nleb=302)
        g_fd = np.zeros_like(g_an)
        for ia in range(mol_ma.natm):
            for d in range(3):
                cp = c0.copy(); cm = c0.copy()
                cp[ia, d] += h; cm[ia, d] -= h
                ep, _ = smd_cds_energy_grad(cp, zs_ma, desc, is_water=(solv_name == "water"), nleb=302)
                em, _ = smd_cds_energy_grad(cm, zs_ma, desc, is_water=(solv_name == "water"), nleb=302)
                g_fd[ia, d] = (ep - em) / (2.0 * h)
        assert np.max(np.abs(g_an - g_fd)) < 1e-9, f"CDS FD {solv_name}: {np.max(np.abs(g_an - g_fd))}"


def test_s2_ddcosmo_parity_vs_pyscf_and_ddpcm_limits():
    from pyscf.solvent import ddcosmo as pyscf_dd

    mol = _water_mol(basis="def2-svp")
    mf_vac = scf.RHF(mol).run()
    dm = mf_vac.make_rdm1()

    ref = pyscf_dd.DDCOSMO(mol, "water")
    ref.build()
    e_ref, v_ref = ref._get_vind(dm)

    solv = ImplicitSolvent(method="ddcosmo", solvent="water")
    try:
        # Share the exact same PySCF grids for 1e-9 parity
        mf_vac.grids = ref.grids
        solv.bind(mf_vac)
        e_gpu, v_gpu = solv.energy_vmat(dm, is_final=True)
        assert abs(e_gpu - e_ref) < 1e-9
        assert np.max(np.abs(v_gpu - v_ref)) < 1e-9
    finally:
        solv.close()

    # ddPCM limits:
    # 1. eps -> inf reproduces ddCOSMO (eps -> inf) identically
    solv_dd_inf = ImplicitSolvent(method="ddcosmo", eps=float("inf"))
    solv_ddp_inf = ImplicitSolvent(method="ddpcm", eps=float("inf"))
    try:
        solv_dd_inf.bind(mf_vac)
        solv_ddp_inf.bind(mf_vac)
        e1, v1 = solv_dd_inf.energy_vmat(dm, is_final=True)
        e2, v2 = solv_ddp_inf.energy_vmat(dm, is_final=True)
        assert abs(e1 - e2) < 1e-9
        assert np.max(np.abs(v1 - v2)) < 1e-9
    finally:
        solv_dd_inf.close()
        solv_ddp_inf.close()

    # 2. Exact Born ion limit for single sphere (Li+ cation, l=0): E = -0.5 * (eps - 1)/eps * Q^2 / R
    mol_ion = gto.M(atom="Li 0 0 0", basis="sto-3g", charge=1, spin=0, verbose=0)
    mf_ion = scf.RHF(mol_ion).run()
    dm_ion = mf_ion.make_rdm1()
    R_ion = 3.5  # bohr
    eps_test = 4.7113  # chloroform (finite eps distinguishes ddPCM from COSMO!)
    solv_ion = ImplicitSolvent(method="ddpcm", eps=eps_test, radii=np.array([R_ion]), lebedev_order=29)
    try:
        solv_ion.bind(mf_ion)
        e_ion, _ = solv_ion.energy_vmat(dm_ion, is_final=True)
        e_born = -0.5 * ((eps_test - 1.0) / eps_test) * (1.0 ** 2) / R_ion
        assert abs(e_ion - e_born) < 5e-4
    finally:
        solv_ion.close()


# ========================================================================================================
# S4: Analytic vs Central Finite-Difference Nuclear Gradients (< 1e-7 Eh/bohr)
# ========================================================================================================

@pytest.mark.parametrize("method,solvent", [
    ("cpcm", "water"),
    ("iefpcm", "water"),
    ("ssvpe", "water"),
    ("smd", "water"),
    ("smd", "toluene"),
    ("ddcosmo", "water"),
    ("ddpcm", "water"),
])
def test_s4_implicit_solvent_analytic_grad_vs_fd(method, solvent):
    mol = _water_mol(basis="def2-svp")
    kwargs = dict(method=method, solvent=solvent)
    if method == "smd":
        kwargs["lebedev_order"] = 29  # 302 pts keeps FD test fast while testing exact SwIG+CDS gradient

    solv = ImplicitSolvent(**kwargs)
    try:
        mf = _solve_rhf_with_hook(mol, solv)
        g_solv, g_mm = solv.grad(mf)
        assert g_mm is None
        g_tot = _rhf_vac_grad(mf) + g_solv
    finally:
        solv.close()

    # Check translational invariance
    assert np.max(np.abs(g_tot.sum(axis=0))) < 1e-7

    # Central FD on O (atom 0) and H1 (atom 1)
    h = 1e-4
    c0 = mol.atom_coords()
    for ia in (0, 1):
        for d in range(3):
            cp = c0.copy(); cm = c0.copy()
            cp[ia, d] += h; cm[ia, d] -= h
            mp = gto.M(atom=[(mol.atom_symbol(k), cp[k]) for k in range(mol.natm)],
                       basis="def2-svp", unit="Bohr", verbose=0)
            mm = gto.M(atom=[(mol.atom_symbol(k), cm[k]) for k in range(mol.natm)],
                       basis="def2-svp", unit="Bohr", verbose=0)
            sp, sm = ImplicitSolvent(**kwargs), ImplicitSolvent(**kwargs)
            try:
                ep = _solve_rhf_with_hook(mp, sp).e_tot
                em = _solve_rhf_with_hook(mm, sm).e_tot
            finally:
                sp.close(); sm.close()
            fd = (ep - em) / (2.0 * h)
            assert abs(g_tot[ia, d] - fd) < 1e-7, f"{method}/{solvent} atom {ia} axis {d}: {g_tot[ia, d]} vs {fd}"


@pytest.mark.parametrize("aniso", [False, True])
def test_s4_variational_thole_pe_grad_qm_and_mm(aniso):
    mol = _water_mol(basis="def2-svp")
    mm_coords = np.array([
        [4.5, 0.2, -0.5],
        [-3.9, -1.8, 2.4],
        [1.1, 4.3, 2.6],
    ])
    mm_charges = np.array([-0.6, 0.35, 0.25])
    mm_dipoles = np.array([
        [0.12, -0.08, 0.05],
        [-0.07, 0.10, -0.06],
        [0.04, 0.09, -0.11],
    ])
    if not aniso:
        pols = np.array([8.5, 5.2, 6.4])
    else:
        pols = np.array([
            [[8.5, 0.4, -0.2], [0.4, 7.8, 0.3], [-0.2, 0.3, 9.1]],
            [[5.2, -0.1, 0.2], [-0.1, 5.8, -0.1], [0.2, -0.1, 4.9]],
            [[6.4, 0.2, 0.1], [0.2, 6.0, -0.2], [0.1, -0.2, 6.8]],
        ])
    sig = 1.2  # Bohr Gaussian smearing

    emb = Embedding(mm_coords, mm_charges, dipoles=mm_dipoles, polarizabilities=pols,
                    thole_a=2.1304, smearing_sigma=sig)
    try:
        mf = _solve_rhf_with_hook(mol, emb)
        g_qm_e, g_mm = emb.grad(mf)
        g_qm = _rhf_vac_grad(mf) + g_qm_e
    finally:
        emb.close()

    # Exact translational invariance of QM + MM combined
    assert np.max(np.abs(g_qm.sum(axis=0) + g_mm.sum(axis=0))) < 1e-8

    h = 1e-4
    # Check QM atom 0
    c0 = mol.atom_coords()
    for d in range(3):
        cp = c0.copy(); cm = c0.copy()
        cp[0, d] += h; cm[0, d] -= h
        mp = gto.M(atom=[(mol.atom_symbol(k), cp[k]) for k in range(mol.natm)],
                   basis="def2-svp", unit="Bohr", verbose=0)
        mm = gto.M(atom=[(mol.atom_symbol(k), cm[k]) for k in range(mol.natm)],
                   basis="def2-svp", unit="Bohr", verbose=0)
        ep = Embedding(mm_coords, mm_charges, dipoles=mm_dipoles, polarizabilities=pols, thole_a=2.1304, smearing_sigma=sig)
        em = Embedding(mm_coords, mm_charges, dipoles=mm_dipoles, polarizabilities=pols, thole_a=2.1304, smearing_sigma=sig)
        try:
            fd = (_solve_rhf_with_hook(mp, ep).e_tot - _solve_rhf_with_hook(mm, em).e_tot) / (2.0 * h)
        finally:
            ep.close(); em.close()
        assert abs(g_qm[0, d] - fd) < 1e-7

    # Check MM site 0 and site 1
    for a in (0, 1):
        for d in range(3):
            cp = mm_coords.copy(); cm = mm_coords.copy()
            cp[a, d] += h; cm[a, d] -= h
            ep = Embedding(cp, mm_charges, dipoles=mm_dipoles, polarizabilities=pols, thole_a=2.1304, smearing_sigma=sig)
            em = Embedding(cm, mm_charges, dipoles=mm_dipoles, polarizabilities=pols, thole_a=2.1304, smearing_sigma=sig)
            try:
                fd = (_solve_rhf_with_hook(mol, ep).e_tot - _solve_rhf_with_hook(mol, em).e_tot) / (2.0 * h)
            finally:
                ep.close(); em.close()
            assert abs(g_mm[a, d] - fd) < 1e-7


def test_s4_track3a_mock_variational_polarizer_and_giao_gauge():
    """Verify Track 3A two-channel variational polarizer callback contract (#15/#19) + exact FD gradient + GIAO gauge."""
    mol = _water_mol(basis="def2-svp")
    sites = np.array([[4.1, -1.2, 0.8], [-3.5, 2.1, -1.4]])
    sigmas = (1.5 * ANG_TO_BOHR, 3.0 * ANG_TO_BOHR)

    # Synthetic smooth variational ML energy E_pol(phi_2s, grad_phi_2s):
    #   E = sum_{a,s} (q0[a,s] * phi[a,s] + 0.5 * c_phi[a,s] * phi[a,s]^2 + 0.5 * c_g[a,s] * |grad_phi[a,s]|^2)
    q0 = np.array([[0.3, -0.1], [-0.25, 0.15]])
    c_phi = np.array([[0.2, 0.1], [0.15, 0.08]])
    c_g = np.array([[-0.8, -0.3], [-0.6, -0.25]])

    class MockVarPolarizer:
        sigmas_bohr = sigmas
        needs_hessian = True

        def __init__(self):
            self._hess = None
            self._forces = None

        def set_last_hess(self, hess_2s):
            self._hess = hess_2s

        def last_mm_forces_au(self):
            return self._forces

        def __call__(self, phi_2s, grad_phi_2s, dm_tot, is_final):
            e_pol = float(
                np.sum(q0 * phi_2s + 0.5 * c_phi * (phi_2s ** 2))
                + np.sum(0.5 * c_g[:, :, None] * (grad_phi_2s ** 2))
            )
            dphi = q0 + c_phi * phi_2s
            dgrad = c_g[:, :, None] * grad_phi_2s
            if self._hess is not None:
                # F_a = -sum_s (dphi * grad_phi + H * dgrad)
                g_mm = np.zeros_like(sites)
                for s_idx in range(len(sigmas)):
                    g_mm += dphi[:, s_idx, None] * grad_phi_2s[:, s_idx, :]
                    h6 = self._hess[:, s_idx, :]
                    dg = dgrad[:, s_idx, :]
                    g_mm[:, 0] += h6[:, 0] * dg[:, 0] + h6[:, 1] * dg[:, 1] + h6[:, 2] * dg[:, 2]
                    g_mm[:, 1] += h6[:, 1] * dg[:, 0] + h6[:, 3] * dg[:, 1] + h6[:, 4] * dg[:, 2]
                    g_mm[:, 2] += h6[:, 2] * dg[:, 0] + h6[:, 4] * dg[:, 1] + h6[:, 5] * dg[:, 2]
                self._forces = -g_mm
            return dphi[:, 0], dgrad[:, 0, :], e_pol, dphi, dgrad

    pol = MockVarPolarizer()
    emb = Embedding(sites, polarizer=pol)
    try:
        mf = _solve_rhf_with_hook(mol, emb)
        g_qm_e, g_mm = emb.grad(mf)
        g_qm = _rhf_vac_grad(mf) + g_qm_e

        # Check GIAO H1 gauge shift for 2-channel variational polarizer
        dm = mf.make_rdm1()
        _, v0 = emb.energy_vmat(dm, is_final=True)
        h1_0 = emb.giao_h1(dm)
    finally:
        emb.close()

    # Exact central FD check on QM atom 0 and MM site 0
    h = 1e-4
    c0 = mol.atom_coords()
    for d in range(3):
        cp = c0.copy(); cm = c0.copy()
        cp[0, d] += h; cm[0, d] -= h
        mp = gto.M(atom=[(mol.atom_symbol(k), cp[k]) for k in range(mol.natm)],
                   basis="def2-svp", unit="Bohr", verbose=0)
        mm = gto.M(atom=[(mol.atom_symbol(k), cm[k]) for k in range(mol.natm)],
                   basis="def2-svp", unit="Bohr", verbose=0)
        ep, em = Embedding(sites, polarizer=MockVarPolarizer()), Embedding(sites, polarizer=MockVarPolarizer())
        try:
            fd = (_solve_rhf_with_hook(mp, ep).e_tot - _solve_rhf_with_hook(mm, em).e_tot) / (2.0 * h)
        finally:
            ep.close(); em.close()
        assert abs(g_qm[0, d] - fd) < 1e-7

    for d in range(3):
        cp = sites.copy(); cm = sites.copy()
        cp[0, d] += h; cm[0, d] -= h
        ep, em = Embedding(cp, polarizer=MockVarPolarizer()), Embedding(cm, polarizer=MockVarPolarizer())
        try:
            fd = (_solve_rhf_with_hook(mol, ep).e_tot - _solve_rhf_with_hook(mol, em).e_tot) / (2.0 * h)
        finally:
            ep.close(); em.close()
        assert abs(g_mm[0, d] - fd) < 1e-7

    # Gauge shift check
    shift = np.array([100.0, -70.0, 130.0])
    mol_s = _water_mol(basis="def2-svp", shift=shift)
    emb_s = Embedding(sites + shift, polarizer=MockVarPolarizer())
    try:
        _solve_rhf_with_hook(mol_s, emb_s)
        h1_s = emb_s.giao_h1(dm)
    finally:
        emb_s.close()
    R_ao = np.zeros((mol.nao, 3))
    for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        R_ao[p0:p1] = mol.atom_coord(ia)
    dR = R_ao[:, None, :] - R_ao[None, :, :]
    exp_dh1 = np.zeros_like(h1_0)
    for x in range(3):
        y, z = (x + 1) % 3, (x + 2) % 3
        exp_dh1[x] = 0.5 * (dR[:, :, y] * shift[z] - dR[:, :, z] * shift[y]) * v0
    assert np.max(np.abs((h1_s - h1_0) - exp_dh1)) < 1e-9


@pytest.mark.parametrize("method", ["cpcm", "iefpcm", "ddcosmo", "ddpcm"])
def test_s2_giao_h1_gauge_invariance_implicit_solvents(method):
    """Exact GIAO gauge-origin shift identity (+(100, -70, 130) bohr) for all implicit continuum models."""
    shift = np.array([100.0, -70.0, 130.0])
    mol0 = _water_mol(basis="def2-svp")
    mols = _water_mol(basis="def2-svp", shift=shift)

    s0 = ImplicitSolvent(method=method, solvent="water")
    ss = ImplicitSolvent(method=method, solvent="water")
    try:
        mf0 = _solve_rhf_with_hook(mol0, s0)
        mfs = _solve_rhf_with_hook(mols, ss)
        assert abs(mf0.e_tot - mfs.e_tot) < 1e-10
        dm0 = mf0.make_rdm1()
        _, v0 = s0.energy_vmat(dm0, is_final=True)
        h1_0 = s0.giao_h1(dm0)
        h1_s = ss.giao_h1(dm0)
    finally:
        s0.close()
        ss.close()

    R_ao = np.zeros((mol0.nao, 3))
    for ia, (_, _, p0, p1) in enumerate(mol0.aoslice_by_atom()):
        R_ao[p0:p1] = mol0.atom_coord(ia)
    dR = R_ao[:, None, :] - R_ao[None, :, :]
    exp_dh1 = np.zeros_like(h1_0)
    for x in range(3):
        y, z = (x + 1) % 3, (x + 2) % 3
        exp_dh1[x] = 0.5 * (dR[:, :, y] * shift[z] - dR[:, :, z] * shift[y]) * v0
    assert np.max(np.abs((h1_s - h1_0) - exp_dh1)) < 1e-9


def test_weakref_no_mf_cycle():
    """Verify ImplicitSolvent.bind(mf) / Embedding.bind(mf) do not create a strong mf <-> hook reference cycle."""
    import weakref

    mol = _water_mol(basis="sto-3g")

    class _DummyMF:
        def __init__(self, m):
            self.mol = m
            self.s = m.intor_symmetric("int1e_ovlp")

    for hook in (
        ImplicitSolvent(method="cpcm", solvent="water"),
        Embedding(np.array([[4.0, 0.0, 0.0]]), np.array([0.5])),
    ):
        mf = _DummyMF(mol)
        mf_ref = weakref.ref(mf)
        mf.hook = hook
        hook.bind(mf)
        del mf
        assert mf_ref() is None, f"{type(hook).__name__} kept strong reference cycle to mf"
        hook.close()
