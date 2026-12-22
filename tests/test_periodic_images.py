"""Periodic images of an embedded box: Ewald kernel, the fitted image charges, energy / Fock consistency, GIAO."""
from __future__ import annotations

import numpy as np
import pytest

from loupdft.periodic_images import PeriodicImages
from loupdft.solvation import Embedding

from test_solvation_ext1e import _solve_rhf_with_hook, _water_mol
from test_solvation_fused import SHIFT, _gauge_shift

L = 26.0


def _box(seed=1, n=20):
    """Neutral random site set around the origin, outside the solute, with dipoles."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-0.5 * L, 0.5 * L, size=(400, 3))
    x = x[np.linalg.norm(x, axis=1) > 6.0][:n]
    q = rng.normal(size=n) * 0.5
    return x, q - q.mean(), rng.normal(size=(n, 3)) * 0.3


def test_kernel_madelung_and_gradient():
    a = 2.0                       # NaCl, nearest-neighbour distance 1
    im = PeriodicImages(np.full(3, a))
    r = np.array([[i, j, k] for i in range(2) for j in range(2) for k in range(2)], float)
    q = (-1.0) ** r.sum(axis=1)
    k = im.kernel(r[:1], r)[0]
    d = np.linalg.norm(r, axis=1)
    assert abs(k @ q + (q[1:] / d[1:]).sum() + 1.7475645946) < 1e-7
    x, _, _ = _box()
    im = PeriodicImages(np.array([L, L + 2.0, L - 1.0]))
    p, h = np.array([[0.3, -1.0, 2.0], [1.0, 1.0, 0.0]]), 1e-4
    g = im.kernel(p, x, dipoles=True)[1]
    for c in range(3):
        e = np.eye(3)[c] * h
        assert np.max(np.abs((im.kernel(p, x + e) - im.kernel(p, x - e)) / (2 * h) - g[..., c])) < 1e-6


def test_image_charges_reproduce_the_lattice_potential():
    mol = _water_mol()
    x, q, dip = _box()
    im = PeriodicImages(np.full(3, L)).bind(mol.atom_coords(), x)
    pts = np.random.default_rng(3).normal(size=(50, 3))
    pts *= (np.random.default_rng(4).uniform(0, 4.5, size=50) / np.linalg.norm(pts, axis=1))[:, None]
    k, g = im.kernel(pts, x, dipoles=True)
    want = k @ q + np.einsum("nmx,mx->n", g, dip)
    got = (im.solvent_charges(q, dip)[None] / np.linalg.norm(pts[:, None] - im.src[None], axis=-1)).sum(axis=1)
    assert np.max(np.abs(want)) > 1e-3
    assert np.max(np.abs(got - want)) < 1e-5 * np.max(np.abs(want)) + 1e-7
    # and the transpose: a neutral charge pair inside, seen at the sites
    a, b = pts[0], pts[1]
    phi_src = 1 / np.linalg.norm(im.src - a, axis=1) - 1 / np.linalg.norm(im.src - b, axis=1)
    ph, gr = im.field_at_sites(phi_src)
    # up to a constant, which a neutral solvent does not feel (the neutralizing background is not harmonic)
    assert np.ptp(ph - (k[0] - k[1])) < 1e-6
    assert np.max(np.abs(gr - (g[0] - g[1]))) < 1e-6
    # self images of that pair
    ks = im.kernel(pts[:2], pts[:2])
    s = np.array([1.0, -1.0])
    assert abs(phi_src @ im.w @ phi_src - s @ ks @ s) < 1e-7


def test_periodic_ion_needs_countercharge():
    from pyscf import gto, scf

    mol = gto.M(atom="He 0 0 0", basis="sto-3g", charge=1, spin=1, verbose=0)
    mf = scf.UHF(mol)
    x = np.array([[6., 0., 0.]])
    images = PeriodicImages([L, L, L])
    with pytest.raises(ValueError, match="neutral"):
        Embedding(x, charges=[0.], images=images).bind(mf)
    emb = Embedding(x, charges=[-1.0 + 1e-6], images=images)
    try:
        emb.bind(mf)
        e, v = emb.energy_vmat(1.0 / mol.intor("int1e_ovlp"))
        assert np.isfinite(e) and np.isfinite(v).all()
    finally:
        emb.close()


class _LinearPolarizer:
    mode, recommended_conv_tol_ha = "physical", 0.0

    def __call__(self, phi, grad, dm, is_final):
        q = -0.02 * phi[:, 0]
        return q - q.mean(), -0.05 * grad[:, 0], None, None, None


@pytest.mark.parametrize("kind", ["static", "polarizer", "split"])
def test_embedding_with_images(kind):
    """Static sites: V = dE/dD and the energy of the explicit lattice kernel. All: GIAO gauge-origin shift."""
    x, q, dip = _box()
    kw = dict(static=dict(charges=q, dipoles=dip, alphas=np.ones(len(x))),
              polarizer=dict(charges=np.zeros(len(x)), polarizer=_LinearPolarizer(), smearing_sigma=1.5),
              split=dict(charges=np.zeros(len(x)), polarizer=_LinearPolarizer(), smearing_sigma=1.5,
                         split=(np.full(len(x), 1.0), np.full(len(x), 1.0))))[kind]
    out = []
    for sh in (np.zeros(3), SHIFT):
        mol = _water_mol(shift=sh)
        emb = Embedding(x + sh, images=PeriodicImages(np.full(3, L)), **kw)
        mf = _solve_rhf_with_hook(mol, emb)
        dm = mf.make_rdm1()
        e0, v = emb.energy_vmat(dm)
        v = np.array(v)
        if kind == "static":
            d = np.random.default_rng(5).normal(size=dm.shape) * 1e-3
            d = d + d.T
            e = [emb.energy_vmat(dm + f * d)[0] for f in (1.0, -1.0)]
            assert abs((e[0] - e[1]) / 2 - np.einsum("ij,ij->", d, v)) < 1e-10
            emb.energy_vmat(dm)
        h1 = np.array(emb.giao_h1(dm))
        out.append((e0, v, h1, mol))
        emb.close()
    assert abs(out[0][0] - out[1][0]) < 1e-8
    assert np.max(np.abs(out[0][1] - out[1][1])) < 1e-8
    assert np.max(np.abs((out[1][2] - out[0][2]) - _gauge_shift(out[0][3], out[0][1]))) < 1e-6
