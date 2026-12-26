"""TenXC v11: two-level shieldings against tight v10 parts, frame changes and unsupported requests."""
import numpy as np
import pytest

pytest.importorskip("pyscf")
pytest.importorskip("basis_set_exchange")

from loupdft.molecular_nmr import shielding
from loupdft.tenxc_v7 import TenXCV7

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
    sigma, _ = shielding(*n2, xc="tenxc_v11", device="native")
    parts = _v10_parts(*n2, "pcSseg-3")
    assert np.abs(sigma - parts["gks"] - parts["corr"]).max() < 0.6


def test_v11_fp32_vs_fp64_correlated_parity(monkeypatch):
    a, _ = shielding(*WATER, xc="tenxc-v11", device="native")
    monkeypatch.setenv("LOUPDFT_V7_NMR_F32", "0")
    b, _ = shielding(*WATER, xc="tenxc-v11", device="native")
    assert np.abs(a - b).max() < 0.01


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
