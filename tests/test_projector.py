"""Frozen-orbital projector (exchange repulsion of embedded waters): placement, energy gradients, GIAO gauge shift,
and the size of the repulsion against a full-QM dimer."""
from __future__ import annotations

import numpy as np
import pytest
from pyscf import gto

from loupdft.projector import FrozenOrbitalProjector, _water_template, ao_rotation, water_projector
from loupdft.solvation import Embedding, SolvEngine

from test_solvation_ext1e import _rhf_vac_grad, _solve_rhf_with_hook, _water_mol
from test_solvation_fused import SHIFT, _gauge_shift

BASIS = "def2-svp"
# two waters H-bonded to the QM water (O at the origin), slightly distorted, Bohr
WATERS = np.array([[[0.1, -0.2, -5.5], [0.2, 0.3, -3.7], [1.7, -0.5, -6.1]],
                   [[0.2, 4.6, 3.6], [1.5, 5.6, 4.3], [-1.4, 5.5, 3.9]]])


def _rot(seed):
    q = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))[0]
    return q * np.linalg.det(q)


@pytest.mark.parametrize("basis,cart", [("def2-tzvpp", False), ("def2-svp", True)])
def test_ao_rotation_reproduces_rotated_orbitals(basis, cart):
    mol = _water_mol(basis=basis, cart=cart)
    rot = _rot(3)
    m2 = gto.M(atom=[(mol.atom_symbol(i), x) for i, x in enumerate(mol.atom_coords() @ rot.T)], basis=basis,
               unit="Bohr", cart=cart, verbose=0)
    pts = np.random.default_rng(4).normal(size=(40, 3))
    c = np.random.default_rng(5).normal(size=(mol.nao, 4))
    a = mol.eval_gto("GTOval", pts) @ c
    b = m2.eval_gto("GTOval", pts @ rot.T) @ (ao_rotation(mol, rot) @ c)
    assert np.max(np.abs(a - b)) < 1e-11


def test_projector_matches_direct_orbitals_and_is_rotation_invariant():
    tmol, c, e = _water_template("hf", BASIS)
    mol = _water_mol(basis=BASIS)
    rot, t = _rot(7), np.array([0.3, 5.5, 0.4])
    x = tmol.atom_coords() @ rot.T + t
    w = gto.M(atom=list(zip("OHH", x)), basis=tmol._basis, unit="Bohr", verbose=0).RHF().run(conv_tol=1e-12)
    sk = gto.intor_cross("int1e_ovlp", mol, w.mol) @ w.mo_coeff[:, :5]
    ref = -2.0 * (sk * w.mo_energy[:5]) @ sk.T
    v = FrozenOrbitalProjector(x, xc="hf", basis=BASIS).bind(mol).v
    assert np.max(np.abs(ref)) > 1e-2
    assert np.max(np.abs(v - ref)) < 1e-6
    assert np.linalg.eigvalsh(v).min() > -1e-12      # purely repulsive


def _emb(waters, charges=True):
    sp = ["O", "H", "H"] * len(waters)
    x = waters.reshape(-1, 3)
    q = np.where(np.array(sp) == "O", -0.7, 0.35)
    return Embedding(x, charges=q if charges else np.zeros(len(x)), alphas=np.full(len(x), 1.2),
                     projector=water_projector(sp, x, xc="hf", basis=BASIS))


def test_projector_gradients_vs_fd():
    mol = _water_mol(basis=BASIS)
    emb = _emb(WATERS)
    mf = _solve_rhf_with_hook(mol, emb)
    g_qm, g_mm = emb.grad(mf)
    g_qm = g_qm + _rhf_vac_grad(mf)
    emb.close()
    assert np.max(np.abs(g_qm.sum(axis=0) + g_mm.sum(axis=0))) < 1e-6
    h = 1e-3

    def energy(c, w):
        m = gto.M(atom=[(mol.atom_symbol(i), x) for i, x in enumerate(c)], basis=BASIS, unit="Bohr", verbose=0)
        e = _emb(w)
        try:
            return _solve_rhf_with_hook(m, e).e_tot
        finally:
            e.close()

    c0 = mol.atom_coords()
    for ia, d in ((0, 2), (1, 1)):
        es = []
        for s in (1, -1):
            c = c0.copy()
            c[ia, d] += s * h
            es.append(energy(c, WATERS))
        assert abs((es[0] - es[1]) / (2 * h) - g_qm[ia, d]) < 2e-6
    for iw, a, d in ((0, 1, 2), (0, 2, 0), (1, 0, 1)):
        es = []
        for s in (1, -1):
            w = WATERS.copy()
            w[iw, a, d] += s * h
            es.append(energy(c0, w))
        assert abs((es[0] - es[1]) / (2 * h) - g_mm[3 * iw + a, d]) < 2e-6


def test_projector_giao_gauge_shift():
    mol, mol_s = _water_mol(basis=BASIS), _water_mol(basis=BASIS, shift=SHIFT)
    p0 = FrozenOrbitalProjector(WATERS, xc="hf", basis=BASIS).bind(mol)
    ps = FrozenOrbitalProjector(WATERS + SHIFT, xc="hf", basis=BASIS).bind(mol_s)
    assert np.max(np.abs(p0.v - ps.v)) < 1e-10
    h0 = p0.giao_h1()
    assert np.max(np.abs(h0 + h0.transpose(0, 2, 1))) < 1e-12
    d = ps.giao_h1() - h0
    assert np.max(np.abs(p0.giao_h1())) > 1e-3
    assert np.max(np.abs(d - _gauge_shift(mol, p0.v))) < 1e-9


@pytest.mark.parametrize("basis,cart", [("pcSseg-1", False), ("def2-tzvpp", False), ("def2-svp", True)])
def test_projector_device_matches_host(basis, cart):
    from loupdft.solvation import SolvEngine

    mol = _water_mol(basis=basis, cart=cart)
    waters = np.concatenate([WATERS + [0.0, 0.0, 0.01 * i] for i in range(7)])
    dm = np.random.default_rng(2).normal(size=(mol.nao, mol.nao))
    dm = dm + dm.T
    host = FrozenOrbitalProjector(waters, xc="hf", basis=basis).bind(mol)
    eng = SolvEngine(mol)
    try:
        dev = FrozenOrbitalProjector(waters, xc="hf", basis=basis).bind(mol, eng)
        assert np.max(np.abs(dev.v - host.v)) < 1e-12 * max(1.0, np.max(np.abs(host.v)))
        h = host.giao_h1()
        assert np.max(np.abs(dev.giao_h1() - h)) < 1e-12 * max(1.0, np.max(np.abs(h)))
        for a, b, tol in zip(dev.grad(dm), host.grad(dm), (1e-11, 1e-8)):
            assert np.max(np.abs(a - b)) < tol * max(1.0, np.max(np.abs(b)))
        assert np.max(np.abs(dev.giao_h1() - h)) < 1e-12 * max(1.0, np.max(np.abs(h)))   # grad restores the state
    finally:
        eng.close()


def test_projector_shielding_gauge_invariance():
    import loupdft.molecular_nmr as mn

    dev = {}
    for proj in (False, True):   # without the projector: what the solver itself leaves
        res = []
        for sh in (np.zeros(3), SHIFT):
            m = _water_mol(basis=BASIS, shift=sh)
            emb = _emb(WATERS + sh)
            if not proj:
                emb.projector = None
            sig, _, mf = mn.shielding(["O", "H", "H"], m.atom_coords() * 0.52917721092, xc="pbe0", basis=BASIS,
                                      auxbasis="def2-universal-jkfit", device="native", conv_tol=1e-11,
                                      return_mf=True, scf_options={"verbose": False, "conv_tol_grad": 1e-9},
                                      embedding=emb)
            res.append(np.asarray(sig))
            mf.close()
            emb.close()
        dev[proj] = np.max(np.abs(res[1] - res[0]))
    # The solver alone leaves 2e-3 ... 4e-2 ppm here, not proportional to the shift; phases on the frozen basis
    # functions (not invariant) give 18 ppm. The exact identity is test_projector_giao_gauge_shift.
    assert max(dev.values()) < 2e-2, dev


class _LinearPolarizer:
    """Physical-mode mock with a single-precision-like noise floor."""

    mode, recommended_conv_tol_ha = "physical", 1e-6

    def __init__(self):
        self.calls, self.rng = 0, np.random.default_rng(0)

    def __call__(self, phi, grad, dm, is_final):
        self.calls += 1
        n = 1.0 + 1e-7 * self.rng.normal(size=len(phi))
        return -0.02 * phi[:, 0] * n, -0.05 * grad[:, 0] * n[:, None], None, None, None


@pytest.mark.parametrize("split", [False, True])
def test_frozen_polarizer_reaches_tight_convergence(split):
    from loupdft.gto_scf import NativeRKS

    mol = _water_mol(basis=BASIS)
    x = WATERS.reshape(-1, 3)
    out = {}
    for freeze in (False, True):
        pol = _LinearPolarizer()
        emb = Embedding(x, charges=np.zeros(len(x)), polarizer=pol, smearing_sigma=1.5 / 0.52917721,
                        split=(np.tile([6.0, 1.0, 1.0], 2), np.tile([1.0, 0.8, 0.8], 2)) if split else None,
                        projector=FrozenOrbitalProjector(WATERS, xc="hf", basis=BASIS), freeze_polarizer=freeze)
        mf = NativeRKS(mol, xc="pbe0", auxbasis="def2-universal-jkfit", embedding=emb, conv_tol=1e-11,
                       conv_tol_grad=1e-8)
        mf.kernel()
        assert mf.converged
        out[freeze] = (mf.e_tot, mf.make_rdm1(), pol.calls, mf.cycles)
        if freeze:
            assert emb._frozen and mf.freeze_cycle is not None and pol.calls <= mf.freeze_cycle + 2
            f = mf.h + mf.get_veff(mf.mo_coeff, mf.mo_occ)[0]
            d = out[True][1]
            assert np.max(np.abs(f @ d @ mf.s - mf.s @ d @ f)) < 1e-7
        mf.close()
        emb.close()
    assert abs(out[True][0] - out[False][0]) < 1e-5
    assert np.max(np.abs(out[True][1] - out[False][1])) < 1e-4


def _born_solve(cavity=None, embedding=None, mol=None, dm=None):
    from types import SimpleNamespace

    from loupdft.solvation import ImplicitSolvent

    sol = ImplicitSolvent(method="iefpcm", solvent="water", cavity=cavity, embedding=embedding)
    sol.bind(SimpleNamespace(mol=mol))
    out = sol.energy_vmat(dm)
    q = sol._engine.pcm_get_state(sol._npts)[0]
    sol.close()
    return out[0], np.array(out[1]), np.array(q)


def test_droplet_cavity_atoms_as_centers_is_the_solute_cavity():
    from loupdft.solvation import ImplicitSolvent

    mol = _water_mol(basis=BASIS)
    dm = mol.RHF().run().make_rdm1()
    radii = ImplicitSolvent(method="iefpcm")._resolve_radii_bohr(mol)
    e0, v0, _ = _born_solve(mol=mol, dm=dm)
    e1, v1, _ = _born_solve(cavity=(mol.atom_coords(), radii), mol=mol, dm=dm)
    assert abs(e0 - e1) < 1e-10 and np.max(np.abs(v0 - v1)) < 1e-10


def test_droplet_cavity_sees_embedded_multipoles():
    """One sphere: an embedded point charge of -1 at its center cancels the reaction field of a +1 ion there, a
    charge of +1 doubles it (Born), and a dipole adds the Onsager reaction field -2 (eps-1)/(2 eps+1) p / R^3."""
    mol = gto.M(atom="He 0 0 0", charge=1, spin=1, basis="sto-3g", unit="Bohr", verbose=0)
    s = mol.intor("int1e_ovlp")
    dm = 1.0 / s                                    # one electron, total charge +1
    r, eps = 12.0, 78.3553
    cav = (np.zeros((1, 3)), np.array([r]))
    born = -0.5 * (1.0 - 1.0 / eps) / r
    e0, v0, _ = _born_solve(cavity=cav, mol=mol, dm=dm)
    assert abs(e0 - born) < 3e-3 * abs(born)
    for q, fac in ((-1.0, 0.0), (1.0, 2.0)):
        emb = Embedding(np.zeros((1, 3)), charges=np.array([q]), alphas=np.array([1.0]))
        e, v, _ = _born_solve(cavity=cav, embedding=emb, mol=mol, dm=dm)
        assert abs(e - fac ** 2 * e0) < 1e-6
        assert np.max(np.abs(v - fac * v0)) < 1e-6
    # field of the reaction to an embedded dipole, read off as the change of <r> coupling of an s-p basis
    mol2 = gto.M(atom="He 0 0 0", basis={"He": [[0, [0.8, 1.0]], [1, [0.8, 1.0]]]}, unit="Bohr", verbose=0)
    dm2 = np.zeros((4, 4))
    dm2[0, 0] = 2.0
    p = np.array([[0.0, 0.0, 0.7]])
    emb = Embedding(np.zeros((1, 3)), charges=np.zeros(1), dipoles=p, alphas=np.array([1.0]))
    v = _born_solve(cavity=cav, embedding=emb, mol=mol2, dm=dm2)[1]
    field = 2.0 * (eps - 1.0) / (2.0 * eps + 1.0) * p[0, 2] / r ** 3
    want = field * mol2.intor("int1e_r")[2]         # electron (-1) in the potential -field . r
    assert np.max(np.abs(v[0, 1:] - want[0, 1:])) < 1e-2 * np.max(np.abs(want))


def test_shielding_per_atom_basis():
    """One basis name per atom: all equal gives the plain result; mixed names give PySCF's energy of that basis."""
    import loupdft.molecular_nmr as mn

    x = np.vstack([_water_mol(basis=BASIS).atom_coords(), WATERS[0]]) * 0.52917721092
    kw = dict(xc="pbe0", device="native", conv_tol=1e-10, scf_options={"verbose": False}, return_mf=True)
    out = []
    for basis in ("pcSseg-1", ["pcSseg-1"] * 6, ["pcSseg-1"] * 3 + ["6-31g"] * 3):
        _, iso, mf = mn.shielding(list("OHHOHH"), x, basis=basis, **kw)
        out.append((np.asarray(iso), mf.e_tot))
        mf.close()
    assert np.max(np.abs(out[0][0] - out[1][0])) < 1e-6
    mol = gto.M(atom=list(zip(["O", "H", "H", "O1", "H1", "H1"], x)), verbose=0,
                basis={"O": "pcSseg-1", "H": "pcSseg-1", "O1": "6-31g", "H1": "6-31g"})
    ref = mol.RKS(xc="pbe0").density_fit(auxbasis="def2-universal-jkfit").run(conv_tol=1e-10)
    assert abs(out[2][1] - ref.e_tot) < 2e-5
    with pytest.raises(ValueError):
        mn.shielding(list("OHHOHH"), x, basis=["pcSseg-1"] * 5, **kw)


def test_solvent_projector_mixture_and_ions():
    """Any molecule: kinds and conformers get their own template, same V on device and host, exact rotations, GIAO
    gauge shift; water alone reproduces water_projector."""
    from loupdft.projector import solvent_projector, water_projector

    rng = np.random.default_rng(3)
    mecn = np.array([[0, 0, 0], [0, 0, 2.77], [0, 0, 4.95], [1.95, 0, -0.7], [-0.97, 1.69, -0.7],
                     [-0.97, -1.69, -0.7]], float)
    sp = ["C", "C", "N", "H", "H", "H"]
    a = mecn @ _rot(1).T + [6.0, 0.0, 1.0]
    b = mecn @ _rot(2).T + rng.normal(size=(6, 3)) * 0.05 + [-6.5, 1.0, 0.0]
    ion = np.array([[0.5, 6.5, 0.0]])
    species = sp + ["O", "H", "H"] + ["Cl"] + sp
    pos = np.vstack([a, WATERS[0], ion, b])
    ids = np.array([5] * 6 + [6] * 3 + [7] + [8] * 6)
    q = {("Cl",): -1}
    out = []
    for sh in (np.zeros(3), SHIFT):
        mol = _water_mol(shift=sh)
        proj, index = solvent_projector(species, pos + sh, ids, charges=q, xc="hf", basis=BASIS)
        assert len(proj.parts) == 3 and sorted(index.tolist()) == list(range(16))
        host = proj.bind(mol)
        v, h = host.v.copy(), host.giao_h1()
        eng = SolvEngine(mol)
        proj.bind(mol, eng)
        assert np.max(np.abs(proj.v - v)) < 1e-9
        assert np.max(np.abs(proj.giao_h1() - h)) < 1e-9
        eng.close()
        out.append((mol, v, h))
    assert np.max(np.abs(out[0][1] - out[1][1])) < 1e-9
    assert np.max(np.abs(out[1][2] - out[0][2] - _gauge_shift(out[0][0], out[0][1]))) < 1e-8
    mol = _water_mol()
    w = np.vstack(WATERS)
    n = len(w)
    p1 = solvent_projector(["O", "H", "H"] * (n // 3), w, np.arange(n) // 3, xc="hf", basis=BASIS)[0].bind(mol)
    p2 = water_projector(["O", "H", "H"] * (n // 3), w, xc="hf", basis=BASIS)[0].bind(mol)
    assert np.max(np.abs(p1.v - p2.v)) < 1e-12
