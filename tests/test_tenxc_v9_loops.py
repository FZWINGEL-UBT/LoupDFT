"""Independent finite-field and device CPHF gates for the triangle energy."""

import numpy as np
import pytest

from loupdft.tenxc_v9_loops import LoopConfig, loop_energy


def _molecule(symbols, positions, basis="sto-3g"):
    gto = pytest.importorskip("pyscf.gto")
    return gto.M(atom=list(zip(symbols, positions)), basis=basis, unit="Bohr", verbose=0)


def _orthogonal(rng, n):
    return np.linalg.qr(rng.normal(size=(n, n)))[0]


def test_loop_energy_symmetries_and_nodes():
    rng = np.random.default_rng(7452)
    z = rng.normal(size=(2, 9, 3, 4))
    psi = z[0] + 1j * z[1]
    psi[0, 0] = 0
    w = rng.random(9)
    unitary = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0]
    gauge = np.exp(1j * rng.normal(size=(9, 3, 1)))
    e = loop_energy(psi, w)
    assert e > 1e-6
    for other in (psi.conj(), psi[:, ::-1], (psi @ unitary) * gauge):
        np.testing.assert_allclose(loop_energy(other, w), e, rtol=2e-14)
    assert loop_energy(psi.real, w) == 0
    assert loop_energy(psi[:, :, :1], w) < 1e-28


@pytest.mark.parametrize("options", [dict(strength=-1.), dict(radii=(1., np.nan)), dict(radii=()),
                                     dict(density_floor=0.), dict(cutoff=np.inf), dict(azimuths=1)])
def test_reject_invalid_loop_parameters(options):
    with pytest.raises(ValueError):
        LoopConfig(**options)


def test_local_stencil_covariance_and_separated_fragments():
    rng = np.random.default_rng(758)
    r = np.array([[0., 0., 0.], [1.4, .4, .1], [.2, 1.6, -.3], [.2, .4, 1.5]])
    cfg = LoopConfig()
    p, w = cfg.triangles(r)
    assert w.size > 0 and np.all(w >= 0.)
    assert w.sum() <= len(r) * cfg.strength * (1 + 1e-13)
    assert np.min(np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=-1)) > .1
    assert not cfg.triangles(r[:1])[1].size
    shift = np.array([14.5, 1.2, -.8])
    both, both_w = cfg.triangles(np.vstack([r, r + shift]))
    # Compare as measures, not the incidental traversal order of the spatial index.
    def same_measure(points, weights, ref, ref_w):
        from scipy.spatial import cKDTree
        dist, index = cKDTree(ref.reshape(-1, 9)).query(points.reshape(-1, 9))
        np.testing.assert_array_equal(np.sort(index), np.arange(len(ref)))
        assert np.max(dist) < 1e-11
        np.testing.assert_allclose(weights, ref_w[index], atol=1e-14)
    same_measure(both, both_w, np.vstack([p, p + shift]), np.tile(w, 2))
    # A tetrahedral centre has a vanishing transverse dipole and quadrupole
    # about each bond. Permutations must not pick one of the tied neighbours.
    tetra = np.array([[0., 0., 0.], [1., 1., 1.], [1., -1., -1.], [-1., 1., -1.], [-1., -1., 1.]])
    for centres in (r, tetra):
        p, w = cfg.triangles(centres)
        for sign in (-1, 1):
            q = _orthogonal(rng, 3) * sign
            pp, ww = cfg.triangles(centres[::-1] @ q + shift)
            same_measure((pp - shift) @ q.T, ww, p, w)


def _finite_hessian(energy, dimension, h):
    d = np.eye(dimension) * h
    a = np.empty((dimension, dimension))
    for i in range(dimension):
        for j in range(i + 1):
            v, u = d[i], d[j]
            a[i, j] = a[j, i] = (energy(v + u) - energy(v - u) - energy(u - v) + energy(-v - u)) / (4*h*h)
    return a


def test_device_schur_tensor_from_finite_london_energy():
    """Use a controlled gap-only reference so exchange cannot mask J^tWJ or J^tWb.

    Differentiate a *scalar* joint energy in the independent variables (u,B,m),
    including the actual nuclear operator. Eliminate u by a dense Schur complement.
    No CPHF projection, link derivatives or native tensor contractions in the oracle.
    """
    from loupdft.gto import DensityFit
    from loupdft.molecular_nmr import _atom_terms

    mol = _molecule("HHHH", [[.2, -.4, .3], [1.6, .3, -.2], [-.2, 1.7, .1], [.1, -.3, 1.6]])
    from pyscf import df

    fit = DensityFit(mol, df.addons.make_auxmol(mol, "def2-universal-jkfit"), grid_gib=0)
    rng = np.random.default_rng(312)
    c = np.linalg.solve(np.linalg.cholesky(mol.intor_symmetric("int1e_ovlp")).T, _orthogonal(rng, 4))
    co, cv = c[:, :2], c[:, 2:]
    eps = np.array([-1., -.5, .2, .35])
    gaps = eps[2:, None] - eps[None, :2]
    rhs = rng.normal(size=(3, 2, 2)) * .2
    s1 = -mol.intor("int1e_igovlp", 3)
    left = -co @ (co.T @ s1 @ co)
    fit.set_k_right(co)
    cfg = LoopConfig(strength=2., azimuths=8, density_floor=.015)
    pts, w = cfg.triangles(mol.atom_coords())
    ao = mol.eval_gto("GTOval", pts.reshape(-1, 3)).reshape(len(w), 3, 4)
    phase = -.5 * np.cross(mol.atom_coords(), pts[:, :, None, :])
    dia, op = _atom_terms(mol, 2 * co @ co.T)
    probe = 1

    def energy(x):
        u, b, m = x[:4].reshape(2, 2), x[4:7], x[7:]
        dc = cv @ u + .5 * np.einsum("x,xpi->pi", b, left)
        # A first-order metric retraction suffices: the real-state loop and its
        # gradient vanish, so second-order orbital changes drop out identically.
        psi = (ao * np.exp(1j * (phase @ b))) @ (co + 1j * dc)
        links = psi @ psi.conj().swapaxes(1, 2)
        norm = np.prod(links.diagonal(axis1=1, axis2=2).real + cfg.density_floor, axis=1)
        ell = (links[:, 0, 1] * links[:, 1, 2] * links[:, 2, 0]).imag / norm
        d = 2 * dc @ co.T
        para = np.einsum("yij,ji->y", op[probe], d - d.T)
        return (2 * np.sum(gaps * u**2) - 4 * b @ (rhs.reshape(3, -1) @ u.ravel())
                + .5 * w @ ell**2 + (b @ dia[probe] + para) @ m)

    h = _finite_hessian(energy, 10, 4e-5)
    h = (4 * _finite_hessian(energy, 10, 2e-5) - h) / 3
    stiffness = h[:4, :4] - 4 * np.diag(gaps.ravel())
    b_source = h[:4, 4:7] + 4 * rhs.reshape(3, -1).T
    assert np.linalg.eigvalsh(stiffness).min() > -1e-10
    assert np.linalg.norm(stiffness) > 1e-5 and np.linalg.norm(b_source) > 1e-6
    ref = h[4:7, 7:] - h[4:7, :4] @ np.linalg.solve(h[:4, :4], h[:4, 7:])
    stats = {}
    (d, p), _ = fit._cphf(c, eps, rhs, 0., 1e-11, 40, False, False, left=left, loop=cfg, timings=stats)
    assert stats["cphf_residual"] < 1e-11
    np.testing.assert_allclose((d + p)[probe], ref, atol=4e-10, rtol=1e-9)
    with pytest.warns(UserWarning, match="not converged"):
        fit._cphf(c, eps, rhs, 0., 1e-11, 0, False, False, left=left, loop=cfg, timings=stats)
    assert stats["cphf_residual"] == pytest.approx(1.)


def test_homogeneous_direction_and_mixed_solvent_response():
    from loupdft.molecular_nmr import giao_shielding, shielding
    from loupdft.solvation import ImplicitSolvent
    from loupdft.tenxc_v9_magnetic import MagneticModel, MagneticProbes, magnetic_observations

    # No exact exchange cache for PBE. All AO centres lie on z; the London
    # and metric sources vanish along z, even when the transverse RHS is active.
    cfg = LoopConfig()
    solvent = ImplicitSolvent("cpcm", eps=78.355)
    _, _, mf = shielding("CO", [[0., 0., 0.], [0., 0., 1.13]], device="native", xc="pbe",
                          solvent=solvent, basis="6-31g", grid_level=1, return_mf=True)
    mol = mf.mol
    xyz = mol.atom_coords()
    no = mol.nelectron // 2
    rhs = np.ones((3, mol.nao - no, no))
    rhs[2] = 0.
    (_, para), _ = mf.fit._cphf(mf.mo_coeff, mf.mo_energy, rhs, 0., 1e-10, 40, False, False,
                                left=np.zeros((3, mol.nao, no)), loop=cfg)
    np.testing.assert_array_equal(para[:, 2], 0.)
    assert np.linalg.norm(para[:, :2]) > 1e-5

    model = MagneticModel(compensated={"current": .02})
    widths = [0., model.p, model.q]
    probes = MagneticProbes(np.tile(xyz, (3, 1)), np.repeat(widths, mol.natm))
    raw = giao_shielding(mf, probes=probes, loop=cfg)
    point, p, q = np.split(raw, 3)
    features = magnetic_observations(xyz, mol.atom_charges(), {model.p: p, model.q: q})
    expected, _ = model.predict(xyz, MagneticProbes(xyz), features)
    got = giao_shielding(mf, magnetic=model, loop=cfg)
    assert np.linalg.norm(expected) > 1e-4
    np.testing.assert_allclose(got, point + expected, atol=1e-7, rtol=1e-9)


def test_native_pbe0_nonzero_and_one_occupied_null():
    from loupdft.molecular_nmr import giao_shielding, shielding

    for species, xyz in [("HH", [[0., 0., 0.], [0., 0., .73]]),
                         ("OHH", [[0., 0., 0.], [.755, 0., .57], [-.755, 0., .57]])]:
        _, _, mf = shielding(species, xyz, basis="6-31g", grid_level=1, device="native", return_mf=True)
        base = giao_shielding(mf, tol=1e-9, loop=LoopConfig(strength=0))
        got, parts = giao_shielding(mf, tol=1e-9, return_parts=True, loop=LoopConfig())
        if species == "HH":
            np.testing.assert_allclose(got, base, atol=1e-8, rtol=1e-9)
        else:
            assert parts["timings"]["cphf_gpu"] and parts["timings"]["loop_triangles"] > 0
            assert np.max(np.abs(got - base)) > 1e-4


def test_linear_molecule_rotation_translation_and_angular_convergence():
    from loupdft.molecular_nmr import giao_shielding, shielding

    # HF avoids conflating the loop's azimuth quadrature with the DFT grid.
    xyz = np.array([[0., 0., 0.], [0., 0., 1.13]])
    q = -_orthogonal(np.random.default_rng(56), 3)
    opts = dict(device="native", xc="hf", basis="6-31g", loop=LoopConfig(), return_mf=True)
    sig, _, mf = shielding("CO", xyz, **opts)
    ref = giao_shielding(mf, loop=LoopConfig(azimuths=24))
    assert np.max(np.abs(sig - giao_shielding(mf))) > 1e-5
    np.testing.assert_allclose(sig, ref, rtol=1e-7, atol=2e-5)
    moved, _, _ = shielding("OC", (xyz @ q + [.8, -.4, .3])[::-1], **opts)
    np.testing.assert_allclose(moved[::-1], q.T @ sig @ q, atol=2e-3, rtol=2e-5)
