"""GPU tests for the fused Pauli wall (ext1e V_ext / GIAO h1 / QM gradient in one pass) and the cheaper IEF-PCM
SCF option (adaptive linear-solver tolerance).

Every fused result is compared with the separate pauli_* passes (which test_solvation_ext1e.py checks against
libcint and finite differences), plus a finite-difference gradient and the exact GIAO gauge-origin shift identity.
"""

from __future__ import annotations

import numpy as np
import pytest
from pyscf import gto

from loupdft.solvation import Embedding, ImplicitSolvent, SolvEngine

from test_solvation_ext1e import _rhf_vac_grad, _solve_rhf_with_hook, _water_mol

SHIFT = np.array([100.0, -70.0, 130.0])


def _sites(seed=7, n=7):
    rng = np.random.default_rng(seed)
    sites = rng.uniform(-3.5, 3.5, size=(n, 3))
    sites[:, 2] += 1.0
    charges = rng.uniform(-0.8, 0.8, size=n)
    dipoles = rng.uniform(-0.3, 0.3, size=(n, 3))
    zetas = rng.uniform(0.6, 1.6, size=n)
    zetas[1] = 0.0  # one bare point charge
    amps = rng.uniform(0.5, 2.5, size=n)
    amps[2] = 0.0  # one site without wall
    betas = rng.uniform(0.6, 1.3, size=n)
    return sites, charges, dipoles, zetas, amps, betas


def _gauge_shift(mol, v):
    R_ao = np.zeros((mol.nao, 3))
    for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        R_ao[p0:p1] = mol.atom_coord(ia)
    dR = R_ao[:, None, :] - R_ao[None, :, :]
    out = np.zeros((3,) + v.shape)
    for x in range(3):
        y, z = (x + 1) % 3, (x + 2) % 3
        out[x] = 0.5 * (dR[:, :, y] * SHIFT[z] - dR[:, :, z] * SHIFT[y]) * v
    return out


# ========================================================================================================
# Fused Pauli wall: engine level
# ========================================================================================================

@pytest.mark.parametrize("basis,cart", [("def2-svp", False), ("def2-tzvpp", False), ("def2-svp", True)])
@pytest.mark.parametrize("with_dip", [False, True])
def test_fused_pauli_engine_parity(basis, cart, with_dip):
    mol = _water_mol(basis=basis, cart=cart)
    rng = np.random.default_rng(3)
    dm = rng.standard_normal((mol.nao, mol.nao))
    dm = 0.05 * (dm + dm.T)
    sites, q, p, z, a, b = _sites()
    p = p if with_dip else None

    eng = SolvEngine(mol)
    try:
        v_sep = eng.ext_vmat(sites, q, p, z) + eng.pauli_vmat_giao(sites, a, b, need_v=True)[0]
        v_fus = eng.ext_vmat(sites, q, p, z, pauli_amps=a, pauli_betas=b)
        assert np.max(np.abs(v_fus - v_sep)) < 1e-12 * max(1.0, np.max(np.abs(v_sep)))

        h_sep = eng.ext_giao_h1(sites, q, p, z) + eng.pauli_vmat_giao(sites, a, b, need_v=False, need_h1=True)[1]
        h_fus = eng.ext_giao_h1(sites, q, p, z, pauli_amps=a, pauli_betas=b)
        assert np.max(np.abs(h_fus - h_sep)) < 1e-12 * max(1.0, np.max(np.abs(h_sep)))

        g_sep = eng.ext_grad_qm(dm, sites, q, p, z) + eng.pauli_grad(dm, sites, a, b, need_mm=False)[0]
        g_fus = eng.ext_grad_qm(dm, sites, q, p, z, pauli_amps=a, pauli_betas=b)
        assert np.max(np.abs(g_fus - g_sep)) < 1e-11

        # Wall only (no charges/dipoles) through the fused entry points equals the dedicated Pauli kernels
        v_w = eng.ext_vmat(sites, None, None, None, pauli_amps=a, pauli_betas=b)
        assert np.max(np.abs(v_w - eng.pauli_vmat_giao(sites, a, b)[0])) < 1e-13
        g_w = eng.ext_grad_qm(dm, sites, None, None, None, pauli_amps=a, pauli_betas=b)
        assert np.max(np.abs(g_w - eng.pauli_grad(dm, sites, a, b, need_mm=False)[0])) < 1e-12
    finally:
        eng.close()


# ========================================================================================================
# Fused Pauli wall: Embedding (static and Thole PE paths)
# ========================================================================================================

def _embedding(kind, fuse, sites, q, p, z, a, b):
    kw = dict(pauli_wall=(a, b), fuse_pauli=fuse)
    if kind == "static":
        return Embedding(sites, charges=q, dipoles=p, alphas=z, **kw)
    alphas_pol = np.full(len(sites), 1.4)
    return Embedding(sites, charges=q, alphas=z, polarizabilities=alphas_pol, **kw)


@pytest.mark.parametrize("kind", ["static", "pe"])
def test_fused_pauli_embedding_energy_grad_giao(kind):
    mol = _water_mol(basis="def2-svp")
    sites, q, p, z, a, b = _sites(seed=11, n=5)
    sites = sites * 1.6  # keep sites outside the molecule (well-conditioned SCF)

    res = {}
    for fuse in (False, True):
        emb = _embedding(kind, fuse, sites, q, p, z, a, b)
        try:
            mf = _solve_rhf_with_hook(mol, emb)
            dm = mf.make_rdm1()
            g_qm, g_mm = emb.grad(mf)
            res[fuse] = (mf.e_tot, g_qm + _rhf_vac_grad(mf), g_mm, emb.giao_h1(dm), dm)
        finally:
            emb.close()
    e0, gq0, gm0, h0, _ = res[False]
    e1, gq1, gm1, h1, dm = res[True]
    assert abs(e1 - e0) < 1e-10
    assert np.max(np.abs(gq1 - gq0)) < 1e-9
    assert np.max(np.abs(gm1 - gm0)) < 1e-9
    assert np.max(np.abs(h1 - h0)) < 1e-9

    # Newton's third law across QM + MM (the wall and electrostatics are translation invariant together)
    assert np.max(np.abs(gq1.sum(axis=0) + gm1.sum(axis=0))) < 1e-7

    # Central FD of the fused total energy along one QM coordinate
    h = 1e-4
    c0 = mol.atom_coords()
    ia, d = 1, 2
    es = []
    for sgn in (1.0, -1.0):
        c = c0.copy()
        c[ia, d] += sgn * h
        m = gto.M(atom=[(mol.atom_symbol(k), c[k]) for k in range(mol.natm)], basis="def2-svp", unit="Bohr",
                  verbose=0)
        emb = _embedding(kind, True, sites, q, p, z, a, b)
        try:
            es.append(_solve_rhf_with_hook(m, emb).e_tot)
        finally:
            emb.close()
    fd = (es[0] - es[1]) / (2.0 * h)
    assert abs(gq1[ia, d] - fd) < 1e-7, (gq1[ia, d], fd)

    # GIAO gauge-origin shift identity for the fused h1 (static path: V includes the wall)
    if kind == "static":
        mol_s = _water_mol(basis="def2-svp", shift=SHIFT)
        e0_ = _embedding(kind, True, sites, q, p, z, a, b)
        es_ = _embedding(kind, True, sites + SHIFT, q, p, z, a, b)
        try:
            mf0 = _solve_rhf_with_hook(mol, e0_)
            mfs = _solve_rhf_with_hook(mol_s, es_)
            dm0 = mf0.make_rdm1()
            _, v0 = e0_.energy_vmat(dm0, is_final=True)
            h1_0 = e0_.giao_h1(dm0)
            h1_s = es_.giao_h1(dm0)
            assert abs(mf0.e_tot - mfs.e_tot) < 1e-9
        finally:
            e0_.close()
            es_.close()
        assert np.max(np.abs((h1_s - h1_0) - _gauge_shift(mol, v0))) < 1e-9


# ========================================================================================================
# IEF-PCM / C-PCM: adaptive solver tolerance
# ========================================================================================================

@pytest.mark.parametrize("method", ["iefpcm", "cpcm"])
def test_pcm_adaptive_tol_matches_tight(method):
    mol = _water_mol(basis="def2-svp")
    out = {}
    for adaptive in (False, True):
        solv = ImplicitSolvent(method=method, solvent="water", adaptive_tol=adaptive)
        try:
            mf = _solve_rhf_with_hook(mol, solv)
            iters_scf = solv.total_iters
            assert solv.last_tol == solv.tol  # the final (is_final=True) solve is always tight
            dm = mf.make_rdm1()
            g, _ = solv.grad(mf)
            h1 = solv.giao_h1(dm)
            # after is_final the adaptive phase is over: a large density change still solves tightly
            solv.energy_vmat(2.0 * dm, is_final=False)
            assert solv.last_tol == solv.tol
            out[adaptive] = (mf.e_tot, g + _rhf_vac_grad(mf), h1, iters_scf)
        finally:
            solv.close()
    e0, g0, h0, it0 = out[False]
    e1, g1, h1, it1 = out[True]
    assert abs(e1 - e0) < 1e-9
    assert np.max(np.abs(g1 - g0)) < 1e-7
    assert np.max(np.abs(h1 - h0)) < 1e-8
    assert it1 < it0, (it1, it0)



# ========================================================================================================
# Nucleus + electron cloud sites (site_zval)
# ========================================================================================================

def test_nucleus_cloud_params_table():
    from math import factorial

    from loupdft.qmml import split_cloud_sigma_bohr
    from loupdft.solvation import BOHR_TO_ANG, nucleus_cloud_params

    symbols = ["H", "C", "N", "O", "Na", "Cl"]
    zv, zt = nucleus_cloud_params(symbols)
    np.testing.assert_array_equal(zv, [1, 4, 5, 6, 1, 7])
    # Independent normalized radial integral for H 1s, second-row 2p, Na 3s and Cl 3p.
    for el, n, orbital, alpha in zip(symbols, [1, 2, 2, 2, 3, 3],
                                     [1.24, 1.5679, 1.9170, 2.2266, 0.8358, 2.0387], zt):
        r2 = factorial(2*n + 2) / factorial(2*n) / (2 * orbital)**2
        assert 3 / (2 * alpha**2) == pytest.approx(r2, rel=1e-13)
        assert 3 * split_cloud_sigma_bohr(el)**2 == pytest.approx(r2, rel=1e-13)
    zv2, zt2 = nucleus_cloud_params(["O"], zval={"O": 2.0}, sigma_ang={"O": 0.4})
    assert zv2[0] == 2.0 and abs(1.0 / (np.sqrt(2.0) * zt2[0]) * BOHR_TO_ANG - 0.4) < 1e-12
    with pytest.raises(KeyError):
        nucleus_cloud_params(["Xe"])
    for bad in (0.0, -0.5, np.nan, np.inf):
        with pytest.raises(ValueError, match="width"):
            nucleus_cloud_params(["O"], sigma_ang={"O": bad})


def test_invalid_site_counts_before_native_calls():
    with pytest.raises(ValueError, match="cavity radii"):
        ImplicitSolvent(method="iefpcm", cavity=(np.zeros((2, 3)), [3.0]))
    mol = _water_mol(basis="sto-3g")
    eng = SolvEngine(mol)
    try:
        x = mol.atom_coords()
        with pytest.raises(ValueError, match="dipoles"):
            eng.pcm_set_sites(x, dipoles=np.zeros((mol.natm + 1, 3)))
        with pytest.raises(ValueError, match="zval"):
            eng.ext_vmat(x, np.ones(mol.natm), zetas=np.ones(mol.natm), zval=np.ones(mol.natm + 1))
        with pytest.raises(ValueError, match="projector weights"):
            eng.proj_setup(mol, x[None], np.ones((1, 1, mol.nao_cart())), np.ones(2), np.zeros((1, 3)))
    finally:
        eng.close()


@pytest.mark.parametrize("basis,cart", [("def2-svp", False), ("def2-tzvpp", False), ("def2-svp", True)])
def test_nucleus_cloud_engine_parity(basis, cart):
    mol = _water_mol(basis=basis, cart=cart)
    rng = np.random.default_rng(5)
    dm = rng.standard_normal((mol.nao, mol.nao))
    dm = 0.05 * (dm + dm.T)
    sites, q, p, z, a, b = _sites(seed=21)
    zv = rng.uniform(1.0, 6.0, size=len(sites))

    eng = SolvEngine(mol)
    try:
        pk = dict(pauli_amps=a, pauli_betas=b)
        v_ref = eng.ext_vmat(sites, q - zv, p, z, **pk) + eng.ext_vmat(sites, zv)
        v_nc = eng.ext_vmat(sites, q, p, z, **pk, zval=zv)
        assert np.max(np.abs(v_nc - v_ref)) < 1e-12 * max(1.0, np.max(np.abs(v_ref)))
        h_ref = eng.ext_giao_h1(sites, q - zv, p, z, **pk) + eng.ext_giao_h1(sites, zv)
        h_nc = eng.ext_giao_h1(sites, q, p, z, **pk, zval=zv)
        assert np.max(np.abs(h_nc - h_ref)) < 1e-12 * max(1.0, np.max(np.abs(h_ref)))
        g_ref = eng.ext_grad_qm(dm, sites, q - zv, p, z, **pk) + eng.ext_grad_qm(dm, sites, zv)
        g_nc = eng.ext_grad_qm(dm, sites, q, p, z, **pk, zval=zv)
        assert np.max(np.abs(g_nc - g_ref)) < 1e-11
    finally:
        eng.close()


def test_nucleus_cloud_embedding_matches_split_sites_fd_and_gauge():
    from loupdft.solvation import nucleus_cloud_params

    mol = _water_mol(basis="def2-svp")
    # two TIP3P-like waters a few bohr away
    sites = np.array([[0.0, 0.0, 5.6], [0.0, 1.43, 6.7], [0.0, -1.43, 6.7],
                      [4.8, 0.3, -2.5], [5.9, 1.2, -1.9], [5.6, -1.3, -2.6]])
    sym = ["O", "H", "H", "O", "H", "H"]
    q = np.array([-0.83, 0.415, 0.415, -0.83, 0.415, 0.415])
    p = np.array([[0.0, 0.0, 0.08], [0.0, 0.02, 0.0], [0.0, -0.02, 0.0],
                  [0.05, 0.0, 0.0], [0.0, 0.03, 0.01], [0.01, -0.03, 0.0]])
    zv, zt = nucleus_cloud_params(sym)
    amps = np.where(np.array(sym) == "O", 1.2, 0.0)
    betas = np.full(len(sym), 0.9)
    n = len(sites)

    def nc_emb(c):
        return Embedding(c, charges=q, dipoles=p, alphas=zt, site_zval=zv, pauli_wall=(amps, betas))

    def split_emb(c):  # the same physics as 2n explicit sites
        return Embedding(np.vstack([c, c]), charges=np.concatenate([q - zv, zv]),
                         dipoles=np.vstack([p, np.zeros_like(p)]), alphas=np.concatenate([zt, np.zeros(n)]),
                         pauli_wall=(np.concatenate([amps, np.zeros(n)]), np.concatenate([betas, betas])))

    out = {}
    for tag, make in (("nc", nc_emb), ("split", split_emb)):
        emb = make(sites)
        try:
            mf = _solve_rhf_with_hook(mol, emb)
            gq, gm = emb.grad(mf)
            if tag == "split":
                gm = gm[:n] + gm[n:]
            out[tag] = (mf.e_tot, gq + _rhf_vac_grad(mf), gm, emb.giao_h1(mf.make_rdm1()))
        finally:
            emb.close()
    e0, gq0, gm0, h0 = out["split"]
    e1, gq1, gm1, h1 = out["nc"]
    assert abs(e1 - e0) < 1e-10
    assert np.max(np.abs(gq1 - gq0)) < 1e-9
    assert np.max(np.abs(gm1 - gm0)) < 1e-9
    assert np.max(np.abs(h1 - h0)) < 1e-9
    assert np.max(np.abs(gq1.sum(axis=0) + gm1.sum(axis=0))) < 1e-7

    # FD: one QM coordinate and one MM site coordinate
    h = 1e-4
    c0 = mol.atom_coords()
    for kind, idx, d in (("qm", 0, 2), ("mm", 0, 2), ("mm", 4, 1)):
        es = []
        for sgn in (1.0, -1.0):
            if kind == "qm":
                c = c0.copy(); c[idx, d] += sgn * h
                m = gto.M(atom=[(mol.atom_symbol(k), c[k]) for k in range(mol.natm)], basis="def2-svp",
                          unit="Bohr", verbose=0)
                emb = nc_emb(sites)
            else:
                m = mol
                s2 = sites.copy(); s2[idx, d] += sgn * h
                emb = nc_emb(s2)
            try:
                es.append(_solve_rhf_with_hook(m, emb).e_tot)
            finally:
                emb.close()
        fd = (es[0] - es[1]) / (2.0 * h)
        an = gq1[idx, d] if kind == "qm" else gm1[idx, d]
        assert abs(an - fd) < 1e-7, (kind, idx, d, an, fd)

    # GIAO gauge-origin shift identity
    mol_s = _water_mol(basis="def2-svp", shift=SHIFT)
    e_a, e_b = nc_emb(sites), nc_emb(sites + SHIFT)
    try:
        mf0 = _solve_rhf_with_hook(mol, e_a)
        _solve_rhf_with_hook(mol_s, e_b)
        dm0 = mf0.make_rdm1()
        _, v0 = e_a.energy_vmat(dm0, is_final=True)
        hh0 = e_a.giao_h1(dm0)
        hhs = e_b.giao_h1(dm0)
    finally:
        e_a.close()
        e_b.close()
    assert np.max(np.abs((hhs - hh0) - _gauge_shift(mol, v0))) < 1e-9


def test_nucleus_cloud_rejects_unsupported_paths():
    mol = _water_mol(basis="def2-svp")
    emb = Embedding(np.array([[0.0, 0.0, 6.0]]), charges=[-0.8], alphas=[1.3], site_zval=[6.0],
                    polarizabilities=np.array([1.4]))
    with pytest.raises(NotImplementedError):
        _solve_rhf_with_hook(mol, emb)
    emb.close()


# ========================================================================================================
# Multi-width field evaluation at embedding sites (ext_phi_field_multi / eval_qm_fields)
# ========================================================================================================

@pytest.mark.parametrize("basis,cart", [("def2-svp", False), ("def2-tzvpp", False), ("def2-svp", True)])
@pytest.mark.parametrize("zetas", [(0.47,), (0.47, 0.235), (0.0, 0.9, 0.47), (1.3, 0.0, 0.6, 0.25)])
def test_phi_field_multi_matches_single_width(basis, cart, zetas):
    mol = _water_mol(basis=basis, cart=cart)
    rng = np.random.default_rng(9)
    dm = rng.standard_normal((mol.nao, mol.nao))
    dm = 0.05 * (dm + dm.T)
    sites = rng.uniform(-6.0, 6.0, size=(150, 3))  # > 2 site tiles, near and far sites
    eng = SolvEngine(mol)
    try:
        for need_hess in (False, True):
            phi, ef, hs = eng.ext_phi_field_multi(dm, sites, zetas, need_phi=True, need_field=True,
                                                  need_hess=need_hess)
            for w, z in enumerate(zetas):
                zz = None if z <= 0.0 else np.full(len(sites), z)
                p1, e1, h1 = eng.ext_phi_field(dm, sites, zetas=zz, need_phi=True, need_field=True,
                                               need_hess=need_hess)
                assert np.max(np.abs(phi[w] - p1)) < 1e-11 * max(1.0, np.max(np.abs(p1)))
                assert np.max(np.abs(ef[w] - e1)) < 1e-11 * max(1.0, np.max(np.abs(e1)))
                if need_hess:
                    assert np.max(np.abs(hs[w] - h1)) < 1e-10 * max(1.0, np.max(np.abs(h1)))
                else:
                    assert hs is None
        # phi only (no field / Hessian outputs requested)
        phi_only, ef_none, _ = eng.ext_phi_field_multi(dm, sites, zetas)
        assert ef_none is None and np.max(np.abs(phi_only - phi)) < 1e-12 * max(1.0, np.max(np.abs(phi)))
        with pytest.raises(Exception):
            eng.ext_phi_field_multi(dm, sites, (0.1,) * 5)
    finally:
        eng.close()


def test_eval_qm_fields_matches_per_width_reference():
    import math

    from loupdft.solvation import _nuclear_fields_at_sites, eval_qm_fields

    mol = _water_mol(basis="def2-svp")
    rng = np.random.default_rng(13)
    dm = rng.standard_normal((mol.nao, mol.nao))
    dm = 0.05 * (dm + dm.T)
    sites = rng.uniform(-5.0, 5.0, size=(40, 3))
    sigmas = (2.83, 5.67, 0.0, 1.2, 3.3)  # five widths: two multi-width passes
    eng = SolvEngine(mol)
    try:
        phi, grad, hess = eval_qm_fields(mol, dm, sites, sigmas, need_hess=True, engine=eng)
        for s_idx, sig in enumerate(sigmas):
            zz = None if sig <= 0.0 else np.full(len(sites), 1.0 / (math.sqrt(2.0) * sig))
            pn, en, hn = _nuclear_fields_at_sites(mol.atom_coords(), mol.atom_charges().astype(float), sites, zz,
                                                  need_hess=True)
            pe, ee, he = eng.ext_phi_field(dm, sites, zetas=zz, need_phi=True, need_field=True, need_hess=True)
            assert np.max(np.abs(phi[:, s_idx] - (pn + pe))) < 1e-11
            assert np.max(np.abs(grad[:, s_idx, :] + (en + ee))) < 1e-11
            assert np.max(np.abs(hess[:, s_idx, :] - (hn + he))) < 1e-10
    finally:
        eng.close()


# ========================================================================================================
# Physical-mode polarizer with the nucleus + cloud split (qmml charge_split) and a fused Pauli wall
# ========================================================================================================

class _LinearPolarizer:
    """Mock physical-mode polarizer: q = -k_q phi, p = k_p E (first probe width); no energy, no Fock adjoints."""

    mode = "physical"

    def __init__(self, n):
        self.n = n

    def __call__(self, phi_2s, grad_2s, dm_tot, is_final):
        q = -0.02 * np.asarray(phi_2s)[:, 0]
        p = -0.05 * np.asarray(grad_2s)[:, 0, :]
        return q, p, None, None, None


def test_coupled_pcm_matches_current_density_and_freeze():
    """Compare solvent-first calls (including final GIAO) with an independent explicit site set."""
    mol = _water_mol(basis="sto-3g")
    mf = mol.RHF().run()
    dm = mf.make_rdm1()
    x = np.array([[3.2, 0.3, -0.6], [3.5, 1.6, 0.0]])
    cavity = (np.zeros((1, 3)), [9.0])
    pol = _LinearPolarizer(len(x))
    emb = Embedding(x, polarizer=pol, split=([6., 1.], [0.72, 0.8]), freeze_polarizer=True)
    pcm = ImplicitSolvent(method="iefpcm", cavity=cavity, embedding=emb)
    try:
        emb.bind(mf)
        pcm.bind(mf)
        for i, density in enumerate((dm, 0.9 * dm, dm)):
            # After freezing, changing D changes the QM reaction field but not the solvent sources.
            if i < 2:
                phi, grad, _ = emb.eval_qm_fields(density, x, need_hess=False)
                q, p, *_ = pol(phi, grad, density, True)
            else:
                assert emb.freeze()
            static = Embedding(x, charges=q, dipoles=p, site_zval=[6., 1.], smearing_sigma=[0.72, 0.8])
            ref = ImplicitSolvent(method="iefpcm", cavity=cavity, embedding=static)
            try:
                ref.bind(mf)
                e, v = pcm.energy_vmat(density, is_final=True)
                er, vr = ref.energy_vmat(density, is_final=True)
                assert abs(e - er) < 1e-10
                np.testing.assert_allclose(v, vr, atol=1e-10, rtol=0)
                np.testing.assert_allclose(pcm.giao_h1(density), ref.giao_h1(density), atol=1e-10, rtol=0)
            finally:
                ref.close()
    finally:
        pcm.close()
        emb.close()


def test_split_polarizer_fused_wall_matches_unfused():
    mol = _water_mol(basis="def2-svp")
    sites, _, _, _, a, b = _sites(seed=5, n=6)
    sites = sites * 1.6
    zval = np.array([6.0, 1.0, 1.0, 6.0, 1.0, 1.0])
    csig = np.array([1.0, 0.8, 0.8, 1.0, 0.8, 0.8])
    res = {}
    for fuse in (False, True):
        emb = Embedding(sites, charges=np.zeros(len(sites)), polarizer=_LinearPolarizer(len(sites)),
                        smearing_sigma=1.5, pauli_wall=(a, b), fuse_pauli=fuse, split=(zval, csig))
        try:
            mf = _solve_rhf_with_hook(mol, emb)
            dm = mf.make_rdm1()
            g_qm, _ = emb.grad(mf)
            res[fuse] = (mf.e_tot, g_qm, emb.giao_h1(dm))
        finally:
            emb.close()
    (e0, g0, h0), (e1, g1, h1) = res[False], res[True]
    assert abs(e1 - e0) < 1e-10
    assert np.max(np.abs(g1 - g0)) < 1e-9
    assert np.max(np.abs(h1 - h0)) < 1e-9
