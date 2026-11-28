"""Gate G5, part 1: fixed-potential diagonalisation against dense eigensolves of the reference Hamiltonian."""

import numpy as np
import pytest

from loupdft.pyref import fields as rf
from loupdft.pyref import hamiltonian as rh
from loupdft.pyref.upf import read_upf
from loupdft.system import System

import util
from test_g2_fields import model_density

KPTS = np.array([[0.0, 0.0, 0.0], [0.25, -0.125, 0.375], [0.5, 0.5, 0.5]])
WEIGHTS = np.array([0.25, 0.5, 0.25])


def eigensolve(s, veff, nbands, tol=1e-10, max_iter=60, seed=7, nconv=0):
    inp = np.concatenate([veff.ravel(), [tol, max_iter, seed, nconv]])
    nks = veff.shape[0] * s.nk
    out = s.op("eigensolve", inp, np.float64, (nks * nbands + 3,))
    return out[:-3].reshape(nks, nbands), int(out[-3]), out[-2], out[-1]


@pytest.mark.parametrize("nspin", [1, 2])
@pytest.mark.parametrize("structure", ["silicon", "triclinic_sio"])
def test_davidson_eigenvalues_match_dense_diagonalisation(structure, nspin):
    st = getattr(util, structure)()
    nb = 8 if structure == "silicon" else 14
    with System(ecut=7.0, kpts=KPTS, weights=WEIGHTS, nspin=nspin, nbands=nb, xc="pbe", **st) as s:
        rng = np.random.default_rng(41)
        miller, rho = model_density(s, st, rng, nspin)
        veff, _ = s.potential(rho)
        # the two highest bands are a buffer: their convergence is set by the gap to the bands left out
        nconv = nb - 2
        eps, iters, resid, ortho = eigensolve(s, veff, nb, tol=1e-10, max_iter=150, nconv=nconv)
        assert resid < 1e-10 and iters < 150
        assert ortho < 1e-12
        upfs = [read_upf(p) for p in st["species"]]
        for ks in range(nspin * s.nk):
            ik, spin = ks % s.nk, ks // s.nk
            m = s.array("sphere_miller", np.int32, (s.npw(ik), 3), ik).astype(int)
            h = rh.dense_h(st["cell"], KPTS[ik], m, s.fft_dims, veff[spin], upfs, st["atom_species"], st["frac"])
            ref = np.linalg.eigvalsh(h)[:nb]
            assert np.abs(eps[ks, :nconv] - ref[:nconv]).max() < 1e-10, (ks, np.abs(eps[ks] - ref).max())
            # buffer bands are variational upper bounds, converged only loosely
            assert np.all(eps[ks] - ref > -1e-11) and np.abs(eps[ks] - ref).max() < 1e-3


def test_davidson_is_reproducible_and_independent_of_the_starting_vectors():
    st = util.silicon()
    with System(ecut=7.0, kpts=KPTS, weights=WEIGHTS, nbands=8, xc="lda_pw", **st) as s:
        rng = np.random.default_rng(43)
        _, rho = model_density(s, st, rng, 1)
        veff, _ = s.potential(rho)
        a = eigensolve(s, veff, 8, seed=1, max_iter=150, nconv=6)[0]
        b = eigensolve(s, veff, 8, seed=1, max_iter=150, nconv=6)[0]
        c = eigensolve(s, veff, 8, seed=2, max_iter=150, nconv=6)[0]
        assert np.array_equal(a, b)
        assert np.abs(a[:, :6] - c[:, :6]).max() < 1e-10
