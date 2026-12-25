"""Embedded waters that respond to the solute with their frozen orbitals (responsive_water.py)."""
import numpy as np
import pytest
from pyscf import gto

torch = pytest.importorskip("torch")

from loupdft.gto_scf import NativeRKS
from loupdft.molecular_nmr import giao_shielding
from loupdft.projector import water_projector
from loupdft.qmml import SnapshotNMRConfig, SnapshotNMRPipeline, _build_pyscf_mol
from loupdft.solvation import ANG_TO_BOHR, Embedding

# Formamide with one water at N-H, one at C=O (both hydrogen-bonded) and one farther out, Angstrom
S = ["C", "O", "N", "H", "H", "H"]
X = np.array([[0, 0, 0], [1.2, 0, 0], [-0.7, 1.13, 0], [-0.55, -0.93, 0], [-1.7, 1.1, 0], [-0.25, 2.03, 0]])
W = np.array([[[-3.63, 1.15, 0.1], [-4.1, 1.2, 0.93], [-4.2, 0.6, -0.45]],
              [[2.9, 1.9, 0.2], [2.3, 1.2, 0.1], [3.7, 1.5, 0.4]],
              [[-1.0, -5.6, 1.0], [-1.5, -4.8, 1.2], [-0.2, -5.3, 0.6]]])
Q, SP = np.array([-0.8, 0.4, 0.4]), ["O", "H", "H"]
BASIS = "6-31g*"


class Charges:
    """Polarizer with charges that do not change."""

    mode, sigmas_bohr = "physical", (1.5 * ANG_TO_BOHR, 3.0 * ANG_TO_BOHR)

    def __init__(self, n):
        self.q = np.tile(Q, n)

    def __call__(self, phi, grad, dm, is_final):
        return self.q.copy(), np.zeros((len(self.q), 3)), None, None, None


@pytest.fixture(scope="module", autouse=True)
def cache(tmp_path_factory):
    with pytest.MonkeyPatch.context() as m:
        m.setenv("LOUPDFT_CACHE", str(tmp_path_factory.mktemp("cache")))
        yield


def shielding(responsive, waters=W, move=lambda x: x, qm=0, r_cut=6.0, basis=BASIS, ghost=False):
    """Isotropic shieldings of formamide; the first qm waters belong to the QM region."""
    from loupdft.responsive_water import ResponsiveWaters

    n = len(waters) - qm
    mol = _build_pyscf_mol(S + SP * qm, move(np.vstack([X, waters[:qm].reshape(-1, 3)])), basis)
    emb = None
    if ghost:   # the QM waters' functions without the waters
        n, sym = 0, S + [f"ghost-{q}" for q in SP * qm]
        mol = gto.M(atom=list(zip(sym, mol.atom_coords())), unit="Bohr", basis=basis, verbose=0)
    if n:
        xw = move(waters[qm:].reshape(-1, 3)) * ANG_TO_BOHR
        pair = water_projector(SP * n, xw, xc="pbe0", basis=basis)
        emb = Embedding(coords=xw, charges=np.zeros(3 * n), polarizer=Charges(n), projector=pair, freeze_polarizer=True,
                        split=(np.tile([6.0, 1.0, 1.0], n), np.tile([0.8, 0.5, 0.5], n)))
        if responsive:
            emb.attach_responsive(ResponsiveWaters(pair[0].coords, pair[1], basis=basis, r_cut=r_cut))
    mf = NativeRKS(mol, xc="pbe0", grid_level=2, conv_tol=1e-9, conv_tol_grad=1e-6, embedding=emb, lagged_hooks=True)
    mf._purpose = "nmr"
    try:
        mf.kernel()
        assert mf.converged
        return np.trace(giao_shielding(mf)[:len(S)], axis1=1, axis2=2) / 3
    finally:
        if responsive:
            emb.responsive.close()
        mf.close()


def test_closer_to_quantum_waters():
    """Two hydrogen-bonded waters in the QM region are the reference, without what their functions alone do."""
    kw = dict(waters=W[:2], basis="pcSseg-1")
    gas = shielding(False, waters=W[:0], basis="pcSseg-1")
    qm = shielding(False, qm=2, **kw) - shielding(False, qm=2, ghost=True, **kw) + gas
    new, old = shielding(True, **kw), shielding(False, **kw)
    e_new, e_old = np.abs(new - qm), np.abs(old - qm)
    print("shift", (qm - gas).round(2), "\nerror, responding", e_new.round(2), "\nerror, fixed", e_old.round(2))
    assert e_new[4] < 0.5 * e_old[4]   # H at the hydrogen bond
    assert e_new[1] < 0.5 * e_old[1]   # carbonyl O


def test_moved_frame():
    """The waters' orbitals, their field response and grids turn and move with the system."""
    q, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    a, b = shielding(True), shielding(True, move=lambda x: x @ q.T + np.array([4.0, -3.0, 6.0]))
    print("largest change", np.abs(a - b).max())
    assert np.abs(a - b)[3:].max() < 5e-3 and np.abs(a - b).max() < 5e-2


def test_nothing_near_changes_nothing():
    far = W[2:] + np.array([0, -4.0, 0])
    np.testing.assert_allclose(shielding(True, waters=far), shielding(False, waters=far), atol=1e-6)


def test_template_cache(monkeypatch, tmp_path):
    from loupdft import responsive_water as rw

    monkeypatch.setenv("LOUPDFT_CACHE", str(tmp_path))
    monkeypatch.setattr(rw, "_TEMPLATES", {})
    a = rw.template((0.96, 0.975, 104.0), "pbe0", BASIS)
    monkeypatch.setattr(rw, "_TEMPLATES", {})
    monkeypatch.setattr(rw, "_solve", lambda *_: pytest.fail("the stored template was not used"))
    b = rw.template((0.96, 0.975, 104.0), "pbe0", BASIS)
    assert all(np.array_equal(getattr(a, k), getattr(b, k)) for k in rw._ARRAYS)
    assert abs(a.q0.sum() + 10) < 1e-9 and np.abs(a.q_mix.sum(axis=1)).max() < 1e-9
    assert np.abs(a.q_occ.sum(axis=1) + 1).max() < 1e-9


def test_templates_side_by_side(monkeypatch, tmp_path):
    from loupdft import responsive_water as rw

    monkeypatch.setenv("LOUPDFT_CACHE", str(tmp_path))
    monkeypatch.setattr(rw, "_TEMPLATES", {})
    shapes = [(0.96, r, 104.0) for r in (0.915, 0.93, 0.945, 0.96)]
    rw.prepare(shapes, "pbe0", BASIS)
    assert all(rw._path(s, "pbe0", BASIS).exists() for s in shapes)
    x = np.array([[0, 0, 0], [0, 0, 1.7], [1.8, 0, 0]])
    assert rw._shape(rw._ordered(x)) == rw._shape(rw._ordered(x[[0, 2, 1]]))


def test_settings():
    assert SnapshotNMRConfig.preset().responsive_water
    for other in (dict(name="hybrid"), dict(name="periodic"), dict(spin=1), dict(freeze_polarizer=False),
                  dict(xc="r2scan"), dict(level="3b", charge_split=False), dict(responsive_water=False)):
        assert not SnapshotNMRConfig.preset(**other).responsive_water
    with pytest.raises(ValueError, match="closed-shell"):
        SnapshotNMRPipeline(SnapshotNMRConfig.preset(responsive_water=True, spin=1), polar_ff=object())
    with pytest.raises(ValueError, match="polarizer"):
        Embedding(coords=np.zeros((3, 3)), charges=Q).attach_responsive(None)
