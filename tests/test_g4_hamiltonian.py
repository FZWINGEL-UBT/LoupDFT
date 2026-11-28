"""Gate G4: kinetic + local + non-local H psi and the density, against explicit dense matrices."""

import numpy as np
import pytest

from loupdft.pyref import hamiltonian as rh
from loupdft.pyref.upf import read_upf
from loupdft.system import System

import util

KPTS = np.array([[0.0, 0.0, 0.0], [0.25, -0.125, 0.375], [-0.4, 0.1, 0.2]])
WEIGHTS = np.array([0.5, 0.3, 0.2])


def spheres_of(s):
    return [s.array("sphere_miller", np.int32, (s.npw(ik), 3), ik).astype(int) for ik in range(s.nk)]


def random_waves(s, nb, rng, nspin=1):
    """x[nks, nb, npw_pad] with zero padding."""
    x = np.zeros((nspin * s.nk, nb, s.npw_pad), complex)
    for ks in range(nspin * s.nk):
        npw = s.npw(ks % s.nk)
        x[ks, :, :npw] = rng.standard_normal((nb, npw)) + 1j * rng.standard_normal((nb, npw))
    return x


@pytest.mark.parametrize("structure", ["lif", "triclinic_sio"])
def test_the_nonlocal_operator_matches_the_reference(structure):
    st = getattr(util, structure)()
    with System(ecut=7.0, kpts=KPTS, weights=WEIGHTS, **st) as s:
        upfs = [read_upf(p) for p in st["species"]]
        nproj, nmax, nat = s.get_i("nproj"), s.get_i("nmax"), len(st["atom_species"])
        assert nproj == sum(upfs[i].nproj for i in st["atom_species"])
        table = s.array("nl_table", np.complex128, (s.nk, nproj, s.npw_pad))
        dblk = s.array("nl_dmat", np.float64, (nat, nmax, nmax))
        D = np.zeros((nproj, nproj))
        off = 0
        for a, sp in enumerate(st["atom_species"]):
            n = upfs[sp].nproj
            D[off:off + n, off:off + n] = dblk[a, :n, :n]
            off += n
        for ik, m in enumerate(spheres_of(s)):
            npw = len(m)
            B = table[ik, :, :npw].T
            assert np.all(table[ik, :, npw:] == 0)
            Bref, Dref = rh.projectors(st["cell"], KPTS[ik], m, upfs, st["atom_species"], st["frac"])
            v, vref = B @ D @ B.conj().T, Bref @ Dref @ Bref.conj().T
            assert np.abs(v - vref).max() < 1e-10 * max(1.0, np.abs(vref).max())


@pytest.mark.parametrize("nspin", [1, 2])
@pytest.mark.parametrize("structure", ["lif", "triclinic_sio"])
def test_h_psi_matches_the_dense_hamiltonian(structure, nspin):
    st = getattr(util, structure)()
    with System(ecut=6.0, kpts=KPTS, weights=WEIGHTS, nspin=nspin, fft_batch=5, **st) as s:
        rng = np.random.default_rng(31)
        upfs = [read_upf(p) for p in st["species"]]
        nb = 7  # not a multiple of the FFT batch: chunks straddle k-points and spins
        veff = rng.standard_normal((nspin, s.nfft))
        x = random_waves(s, nb, rng, nspin)
        inp = np.concatenate([veff.ravel().view(np.uint8), x.ravel().view(np.uint8)])
        hx = s.op("apply_h", inp, np.complex128, x.shape)
        hloc = s.op("apply_h_local", inp, np.complex128, x.shape)
        for ks in range(nspin * s.nk):
            ik, spin = ks % s.nk, ks // s.nk
            m = spheres_of(s)[ik]
            npw = len(m)
            h = rh.dense_h(st["cell"], KPTS[ik], m, s.fft_dims, veff[spin], upfs, st["atom_species"], st["frac"])
            assert np.abs(h - h.conj().T).max() < 1e-12
            ref = x[ks, :, :npw] @ h.T
            scale = np.abs(ref).max()
            assert np.abs(hx[ks, :, :npw] - ref).max() < 1e-11 * scale
            assert np.all(hx[ks, :, npw:] == 0) and np.all(hloc[ks, :, npw:] == 0)
            # the subspace matrix is Hermitian
            sub = x[ks, :, :npw].conj() @ hx[ks, :, :npw].T
            assert np.abs(sub - sub.conj().T).max() < 1e-11 * np.abs(sub).max()


@pytest.mark.parametrize("nspin", [1, 2])
def test_the_density_matches_the_reference_and_integrates_to_the_weights(nspin):
    st = util.triclinic_sio()
    with System(ecut=6.0, kpts=KPTS, weights=WEIGHTS, nspin=nspin, fft_batch=4, **st) as s:
        rng = np.random.default_rng(37)
        nb = 6
        x = random_waves(s, nb, rng, nspin)
        x /= np.linalg.norm(x, axis=2, keepdims=True)
        occ = rng.uniform(0.0, 2.0 / nspin, (nspin * s.nk, nb))
        w = occ * np.tile(WEIGHTS, nspin)[:, None]
        inp = np.concatenate([w.ravel().view(np.uint8), x.ravel().view(np.uint8)])
        rho = s.op("density", inp, np.float64, (nspin, s.nfft))
        sph = spheres_of(s)
        dvol = s.get_d("volume") / s.nfft
        for spin in range(nspin):
            ks = [spin * s.nk + ik for ik in range(s.nk)]
            ref = rh.density(st["cell"], s.fft_dims, sph, [x[k][:, :len(sph[k % s.nk])] for k in ks], [w[k] for k in ks])
            assert np.abs(rho[spin] - ref).max() < 1e-12 * np.abs(ref).max()
            assert abs(rho[spin].sum() * dvol - w[ks].sum()) < 1e-11
        assert rho.min() >= 0.0
