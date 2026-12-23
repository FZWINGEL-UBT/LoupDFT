"""TenXC weighted RI-K: full pair-space oracles are for tiny test systems only."""
import numpy as np
import pytest
from pyscf import df, gto

from loupdft.gto_grad import _atom_of
from loupdft.tenxc_v7 import TenXCV7


_XYZ = np.array([[0.30, 0.21, 0.32], [1.69, -0.13, 0.47],
                 [-0.28, 2.92, 0.19], [0.59, 3.40, 1.26]])
_AUX = {"H": [[0, [0.45, 1.0]], [0, [1.8, 1.0]]]}


def _small(tol, xyz=_XYZ):
    mol = gto.M(atom=[("H", r) for r in xyz], basis="6-31g", unit="Bohr", verbose=0)
    return TenXCV7.v8(mol, auxbasis=_AUX, lr_compress=0, exchange_residual_tol=tol,
                      grid_level=0, dyson_grid_level=0, for_response=True, ozaki_slices=0)


def _factors(fit):
    eye = np.eye(fit.nao)
    return fit.mo_tensor(eye, eye).reshape(-1, fit.naux)


def _oracle(tx):
    mol, aux = tx.mol, tx.auxmol_j
    a, b = tx.a_sr, 1 - tx.a_sr
    v0 = aux.intor("int2c2e")
    b0 = df.incore.aux_e2(mol, aux, intor="int3c2e", aosym="s1").reshape(-1, aux.nao)
    with mol.with_range_coulomb(tx.omega_x), aux.with_range_coulomb(tx.omega_x):
        v1 = aux.intor("int2c2e")
        b1 = df.incore.aux_e2(mol, aux, intor="int3c2e", aosym="s1").reshape(-1, aux.nao)
    c0 = np.linalg.solve(v0, b0.T)
    c1 = np.linalg.solve(v1, b1.T)
    vb, bb = a * v0 + b * v1, a * b0 + b * b1
    primary = bb @ np.linalg.solve(vb, bb.T)
    residual = a * b * (c0 - c1).T @ np.linalg.solve(b * np.linalg.inv(v0) + a * np.linalg.inv(v1), c0 - c1)
    return primary, residual, a * b0 @ c0 + b * b1 @ c1


@pytest.mark.parametrize("separation", [0., 18.])
def test_common_metric_identity_psd_and_rank(separation):
    xyz = _XYZ.copy()
    xyz[2:, 1] += separation
    with _small(0., xyz) as tx:
        tx.build()
        primary, residual, exact = _oracle(tx)
        stats = tx.exchange_stats
        assert stats["residual_rank"] == stats["residual_full_rank"] == tx.auxmol_j.nao
        f = _factors(tx.fit_x)
        p = stats["primary_rank"]
        np.testing.assert_allclose(f[:, :p] @ f[:, :p].T, primary, atol=2e-10)
        np.testing.assert_allclose(f[:, p:] @ f[:, p:].T, residual, atol=2e-10)
        np.testing.assert_allclose(f @ f.T, exact, atol=2e-10)
        assert np.linalg.eigvalsh(exact - primary).min() >= -1e-10
        assert np.trace(residual) > 1e-7
        assert stats["discarded_fraction"] == 0
        assert stats["factor_bytes"] == stats["baseline_factor_bytes"]
    with _small(0.12, xyz) as tx:
        tx.build()
        stats = tx.exchange_stats
        f = _factors(tx.fit_x)
        err = exact - f @ f.T
        vals = np.linalg.eigvalsh(err)
        assert vals.min() >= -2e-10
        assert 0 < stats["residual_rank"] < stats["residual_full_rank"]
        assert stats["factor_bytes"] < stats["baseline_factor_bytes"]
        assert stats["retained_j_bytes"] == tx.fit_j.sparse_bytes
        assert 0 < stats["discarded_fraction"] <= 0.12
        np.testing.assert_allclose(np.trace(err), stats["discarded_trace"], atol=2e-9)
        np.testing.assert_allclose(vals[-1], stats["discarded_spectral_norm"], atol=2e-9)
        np.testing.assert_allclose(np.sqrt(np.mean(err**2)), stats["discarded_pair_rms"], atol=2e-10)
        assert np.trace(err) <= 0.12 * np.trace(residual) + 2e-9


def test_london_projected_exchange_field(monkeypatch):
    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_NMR_MAG_OZ", "0")
    with _small(0.) as tx:
        tx.build()
        eye = np.eye(tx.mol.nao)
        full = tx.fit_x.mo_tensor(eye, eye)
        london = tx.fit_x.giao_mo_tensor(eye, eye)
        p = tx.exchange_stats["primary_rank"]
    with _small(0.12) as tx:
        tx.build()
        rank = tx.exchange_stats["residual_rank"]
        co = np.random.default_rng(42).normal(size=(tx.mol.nao, 2)) * .2
        dm = 2 * co @ co.T
        _, vk = tx.fit_x.giao_jk(co, need_j=False)
        np.testing.assert_allclose(tx.fit_x.giao_k_mat(dm), vk, atol=2e-9)
        np.testing.assert_allclose(vk + vk.transpose(0, 2, 1), 0., atol=1e-12)
        # Recompute the real projector at both imaginary London displacements.
        # Freezing the whole factor, dropping a branch, or conjugating the wrong
        # AO leg changes the sign/magnitude of this derivative.
        def field(h):
            f = full + 1j * h * london
            res = f[..., p:].reshape(3, -1, full.shape[-1] - p)
            gram = (res.conj().transpose(0, 2, 1) @ res).real
            vec = np.linalg.eigh(gram)[1][:, :, -rank:]
            projected = np.concatenate((f[..., :p], (res @ vec).reshape(*f.shape[:3], rank)), axis=-1)
            return np.einsum("xilp,ls,xsjp->xij", projected, dm, projected, optimize=True)

        h = 1e-5
        ref = ((field(h) - field(-h)) / (2 * h)).imag
        assert np.max(np.abs(ref)) > 1e-5
        np.testing.assert_allclose(vk, ref, rtol=2e-7, atol=3e-9)


@pytest.mark.parametrize("tol,tile", [(None, False), (None, True), (0.12, True)])
def test_projected_correlated_exchange(monkeypatch, tol, tile):
    """Indefinite, noncommuting densities: compare against the original full AO route."""
    for name in ("LOUPDFT_NMR_EMU", "LOUPDFT_NMR_MAG_OZ", "LOUPDFT_OZAKI", "LOUPDFT_GIAO_F32"):
        monkeypatch.setenv(name, "0")
    with _small(tol) as tx:
        tx.build()
        rng = np.random.default_rng(417)
        n, o = tx.mol.nao, 3
        c = np.linalg.qr(rng.normal(size=(n, n)))[0]
        co, cv = c[:, :o], c[:, o:]
        c1 = rng.normal(size=(3, n, n)) * 0.1
        co1, cv1 = c1[:, :, :o], c1[:, :, o:]
        u = np.linalg.qr(rng.normal(size=(n, n)))[0]
        m0 = (u * np.linspace(-0.4, 0.5, n)) @ u.T
        m1 = rng.normal(size=(3, n, n)) * 0.1
        m1 -= m1.swapaxes(1, 2).copy()

        for fit in (tx.fit_j, tx.fit_x):
            k0 = fit.get_k(m0)
            k1 = fit.giao_k_mat(m0) + np.stack([fit.get_k(a) for a in m1])
            expected = cv.T @ (k1 @ co + k0 @ co1) - cv1.swapaxes(1, 2) @ k0 @ co
            need_j = fit is tx.fit_j
            if need_j:
                j1, _ = fit.giao_jk(None, dm=m0, need_j=True, need_k=False)
            fit.set_k_right(co)
            with monkeypatch.context() as env:
                if tile:
                    # Uneven [2,1] occupied panels, split AO shell pairs and partial raw slabs.
                    env.setenv("LOUPDFT_GTO_OCHUNK", "2")
                    env.setenv("LOUPDFT_GIAO_FORCE_CHUNK", "3")
                    env.setenv("LOUPDFT_GIAO_FORCE_PMAX", "3")
                ground = fit._k_projected(m0)
                fields = fit._k_projected(m0, dm1=m1, co=co, co1=co1, need_j=need_j)
            y0, y1 = fields[:2]
            np.testing.assert_allclose(ground, k0 @ co, atol=2e-10, rtol=0)
            np.testing.assert_allclose(y0, k0 @ co, atol=2e-10, rtol=0)
            np.testing.assert_allclose(y1, k1 @ co + k0 @ co1, atol=2e-9, rtol=0)
            got = cv.T @ y1 - cv1.swapaxes(1, 2) @ y0
            np.testing.assert_allclose(got, expected, atol=2e-9, rtol=0)
            if need_j:
                np.testing.assert_allclose(fields[2], j1 @ co, atol=2e-9, rtol=0)


def test_displaced_projector_gradient_with_relaxation():
    rng = np.random.default_rng(15)
    x = rng.normal(size=(8, 2)) * .3
    d = x @ x.T
    pc = rng.normal(size=d.shape) * .04
    pc += pc.T

    def evaluate(dx, gradient=False):
        xyz = _XYZ.copy()
        xyz[1, 0] += dx
        with _small(0.12, xyz) as tx:
            tx.build()
            if gradient:
                ho, ha = tx.fit_x.grad_jk(x, 1., j_scale=0., p_corr=pc)
                value = ho[_atom_of(tx.mol) == 1, 0].sum() + ha[_atom_of(tx.auxmol_x) == 1, 0].sum()
            else:
                value = -.25 * np.sum((d + 2 * pc) * tx.fit_x.get_k_factors(x))
            return value, tx.exchange_stats["residual_rank"]

    h = 1e-4
    gp, rp = evaluate(h)
    gm, rm = evaluate(-h)
    analytic, r = evaluate(0., True)
    assert rp == r == rm and 0 < r < 8
    np.testing.assert_allclose(analytic, (gp - gm) / (2 * h), atol=2e-7, rtol=2e-6)


def test_v8_weighted_scf_cphf_and_z_parity(monkeypatch):
    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_NMR_GPU_CORR", "1")
    mol = gto.M(atom="O 0 0 .11; H 0 .76 -.47; H .05 -.76 -.47", basis="sto-3g", verbose=0)
    results = []
    for tol in (None, 0., 1e-4):
        with TenXCV7.v8(mol, auxbasis="def2-universal-jkfit", grid_level=1, dyson_grid_level=1,
                        single_switch=None, coarse_grid_level=None, ozaki_slices=0, conv_tol=1e-11,
                        lr_compress=0., exchange_residual_tol=tol, for_response=True) as tx:
            sigma = tx.giao_shielding(use_thc=False)
            assert tx.converged and np.isfinite(sigma).all()
            results.append((tx.e_scf, sigma))
            if tol is None:
                # Same wavefunction, independent full-AO eigendecomposition/SVD
                # exchange. Compare the entire relaxed tensor, not just its trace.
                with monkeypatch.context() as reference:
                    reference.setenv("LOUPDFT_NMR_GPU_CORR", "0")
                    ao = tx.giao_shielding(use_thc=False)
                np.testing.assert_allclose(sigma, ao, atol=1e-6, rtol=0)
            elif tol:
                assert tx.exchange_stats["residual_rank"] < tx.exchange_stats["residual_full_rank"]
    np.testing.assert_allclose(results[0][0], results[1][0], atol=2e-9, rtol=0)
    np.testing.assert_allclose(results[0][1], results[1][1], atol=1e-4, rtol=0)


@pytest.mark.parametrize("tol", [-1e-6, 1.01, np.nan])
def test_reject_invalid_tolerance(tol):
    with pytest.raises(ValueError, match="exchange_residual_tol"):
        _small(tol)
