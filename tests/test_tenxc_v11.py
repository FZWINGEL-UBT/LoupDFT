"""TenXC v11: two-level shieldings against tight v10 parts, frame changes and unsupported requests."""
import numpy as np
import pytest

pytest.importorskip("pyscf")
pytest.importorskip("basis_set_exchange")

from loupdft.molecular_nmr import shielding
from loupdft.tenxc_v7 import TenXCV7
from loupdft.tenxc_v9_magnetic import MagneticProbes
from loupdft.tenxc_v11 import _build_gpu_lean_nmr_grids, _build_lean_nmr_grids

WATER = ["O", "H", "H"], np.array([[0, 0, 0.11], [0, 0.76, -0.47], [0, -0.76, -0.47]])


def _v10_parts(symbols, positions, hydrogen):
    _, _, tx = shielding(symbols, positions, xc="tenxc-v10", device="native", return_mf=True,
                         basis=["pcSseg-2" if s != "H" else hydrogen for s in symbols])
    with tx:
        return tx.giao_shielding(return_parts=True)[1]


def test_levels_match_tight_v10():
    sigma, iso = shielding(*WATER, xc="tenxc-v11", device="native")
    tight = _v10_parts(*WATER, "pcSseg-3")["gks"] + _v10_parts(*WATER, "pcSseg-1")["corr"]
    assert np.abs(sigma - tight)[1:].max() < 0.02
    assert np.abs(sigma - tight)[0].max() < 0.5
    np.testing.assert_array_equal(iso, np.trace(sigma, axis1=1, axis2=2) / 3)


def test_without_hydrogen_is_one_level():
    n2 = ["N", "N"], np.array([[0, 0, 0], [0, 0, 1.098]])
    sigma, iso = shielding(*n2, xc="tenxc_v11", device="native")
    parts = _v10_parts(*n2, "pcSseg-3")
    assert np.abs(sigma - parts["gks"] - parts["corr"]).max() < 0.6
    np.testing.assert_allclose(sigma[0], sigma[1], atol=1e-2)
    np.testing.assert_allclose(iso[0], iso[1], atol=5e-3)


def test_v11_fp32_vs_fp64_correlated_parity(monkeypatch):
    a, _ = shielding(*WATER, xc="tenxc-v11", device="native")
    monkeypatch.setenv("LOUPDFT_V7_NMR_F32", "0")
    b, _ = shielding(*WATER, xc="tenxc-v11", device="native")
    assert np.abs(a - b).max() < 0.01


def test_v11_giao_f32_override_parity(monkeypatch):
    a, _ = shielding(*WATER, xc="tenxc-v11", device="native")
    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    b, _ = shielding(*WATER, xc="tenxc-v11", device="native")
    assert np.abs(a - b).max() < 0.01


def test_v11_gpu_becke_grid_matches_cpu():
    from pyscf import gto

    mol = gto.M(atom="O 0 0 0.11; H 0 0.76 -0.47; H 0 -0.76 -0.47", basis="pcSseg-1", unit="Angstrom", verbose=0)
    with TenXCV7.v10(mol, fast=True, auxbasis="def2-universal-jkfit") as tx:
        tx.build()
        g_cpu = _build_lean_nmr_grids(tx._integral_mol)
        g_gpu = _build_gpu_lean_nmr_grids(tx._integral_mol, tx.fit_j)
        atoms = tx._integral_mol.atom_coords()
    for a in atoms:
        def qint(g):
            d2 = np.sum((g.coords - a) ** 2, axis=1)
            return np.array([
                np.dot(g.weights, np.exp(-d2)),
                np.dot(g.weights, np.exp(-0.5 * d2) * g.coords[:, 2] ** 2),
            ])
        np.testing.assert_allclose(qint(g_gpu), qint(g_cpu), atol=1e-13, rtol=1e-13)


def test_v11_custom_probes():
    symbols, pos = WATER
    probes = MagneticProbes(np.array([[0.0, 0.0, 2.5], [1.0, 0.0, 0.0]]))
    sig, iso = shielding(symbols, pos, xc="tenxc-v11", device="native", probes=probes)
    assert sig.shape == (2, 3, 3) and iso.shape == (2,)
    assert np.isfinite(sig).all()


def test_translation():
    symbols, positions = WATER
    a, _ = shielding(symbols, positions, xc="tenxc-v11", device="native")
    b, _ = shielding(symbols, positions + [50., -20., 30.], xc="tenxc-v11", device="native")
    assert np.abs(a - b).max() < 1e-3


@pytest.mark.parametrize("bad", [dict(basis="pcSseg-3"), dict(grid_level=2), dict(conv_tol=1e-8), dict(spin=2),
                                 dict(return_mf=True), dict(auxbasis="etb"), dict(device="cpu")])
def test_unsupported(bad):
    with pytest.raises(ValueError, match="TenXC v11"):
        shielding(*WATER, **dict(xc="tenxc-v11", device="native") | bad)


def test_v10_keeps_its_restrictions():
    from pyscf import gto

    mol = gto.M(atom="He 0 0 0", basis="6-31g", verbose=0)
    with TenXCV7.v10(mol, auxbasis="def2-universal-jkfit") as tx:
        tx.run_scf_only()
        with pytest.raises(NotImplementedError):
            tx.giao_shielding(correlated=False)


def test_v11_keeps_v10_unchanged():
    a, _ = shielding(*WATER, xc="tenxc-v10", device="native")
    s11, _ = shielding(*WATER, xc="tenxc-v11", device="native")
    b, _ = shielding(*WATER, xc="tenxc-v10", device="native")
    assert np.isfinite(s11).all()
    np.testing.assert_allclose(b, a, atol=1e-12, rtol=0.0)


def test_v11_gpu_grid_falls_back_above_128_atoms(monkeypatch):
    """Molecules above the 128-atom GPU Becke kernel limit select the CPU lean grid builder."""
    from types import SimpleNamespace
    from loupdft import tenxc_v7, tenxc_v11

    seen = {}

    class _Sentinel(RuntimeError):
        pass

    class _FakeTx:
        def __init__(self):
            self._gpu_grid_builder = None
            self._grid_builder = None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def run_scf_only(self, *args, **kwargs):
            seen["gpu"] = self._gpu_grid_builder
            seen["cpu"] = self._grid_builder
            raise _Sentinel()

    monkeypatch.setattr(tenxc_v7.TenXCV7, "v10", classmethod(lambda cls, mol, **kw: _FakeTx()))
    with pytest.raises(_Sentinel):
        tenxc_v11.two_level_shielding(None, SimpleNamespace(natm=129))
    assert seen["gpu"] is None and seen["cpu"] is tenxc_v11._build_lean_nmr_grids
