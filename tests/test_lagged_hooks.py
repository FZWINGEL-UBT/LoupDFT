"""NativeRKS(lagged_hooks=True): GPU-resident SCF with solvent / embedding potentials refreshed a few times."""
from __future__ import annotations

import numpy as np
import pytest

import loupdft.molecular_nmr as mn
from loupdft.periodic_images import PeriodicImages
from loupdft.solvation import Embedding, ImplicitSolvent

L = 26.0
ANG = np.array([[0.0, 0.0, 0.117], [0.0, 0.757, -0.469], [0.0, -0.757, -0.469]])


def _box(seed=1, n=20):
    """Neutral random site set around the origin, outside the solute, with dipoles."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-0.5 * L, 0.5 * L, size=(400, 3))
    x = x[np.linalg.norm(x, axis=1) > 6.0][:n]
    q = rng.normal(size=n) * 0.5
    return x, q - q.mean(), rng.normal(size=(n, 3)) * 0.3


class _LinearPolarizer:
    mode, recommended_conv_tol_ha = "physical", 0.0

    def __call__(self, phi, grad, dm, is_final):
        q = -0.02 * phi[:, 0]
        return q - q.mean(), -0.05 * grad[:, 0], None, None, None


def _hooks(kind):
    x, q, dip = _box()
    n = len(x)
    pol = dict(charges=np.zeros(n), polarizer=_LinearPolarizer(), smearing_sigma=1.5)
    if kind == "static":
        return dict(embedding=Embedding(x, charges=q, dipoles=dip, alphas=np.ones(n)))
    if kind == "polarizer":
        return dict(embedding=Embedding(x, **pol))
    if kind == "periodic":
        return dict(embedding=Embedding(x, images=PeriodicImages(np.full(3, L)), **pol))
    pcm = ImplicitSolvent(method="iefpcm", solvent="water")
    return dict(solvent=pcm) if kind == "pcm" else dict(solvent=pcm, embedding=Embedding(x, **pol))


@pytest.mark.parametrize("kind", ["static", "polarizer", "periodic", "pcm", "both"])
def test_lagged_matches_every_cycle(kind):
    out = []
    for lagged in (False, True):
        _, iso, mf = mn.shielding(list("OHH"), ANG, xc="pbe0", basis="pcSseg-1", device="native", conv_tol=1e-10,
                                  return_mf=True, scf_options={"verbose": False, "lagged_hooks": lagged,
                                                               "hook_tol": 1e-6}, **_hooks(kind))
        assert mf.converged and mf.resident_scf == lagged
        out.append((mf.e_tot, np.asarray(iso), mf.hook_updates, mf.cycles))
        mf.close()
    assert abs(out[0][0] - out[1][0]) < 1e-8
    assert np.max(np.abs(out[0][1] - out[1][1])) < 5e-3
    assert out[1][2] < out[0][3]
