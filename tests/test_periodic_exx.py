"""Frozen-orbital exchange per input cell, in Ha. The reference uses no FFT or density sphere.

Broqvist, Alkauskas & Pasquarello, arXiv:0909.1648, Eqs. (9)-(22): the correction is
-chi per occupied spatial orbital. For a full uniform mesh the differences of k-points
sample the reciprocal lattice of the Born-von Karman cell, independently of the shift.
"""

import numpy as np
import pytest
from scipy.special import erfc

from loupdft._lib import LoupDFTError
from loupdft.pyref.basis import reciprocal, sphere
from loupdft.pyref.ewald import ewald_energy
from loupdft.system import System

import util

TIGHT = dict(scf_etol=1e-11, scf_rtol=1e-9, scf_max_iter=150)
ENERGY = ("e_x", "e_x_lr", "e_x_sr")
CORRECTION = ("chi", "chi_lr", "chi_sr")


def _madelung(cell):
    return -2 * ewald_energy(cell, [[0., 0., 0.]], [1.], eta=8 / abs(np.linalg.det(cell)) ** (2 / 3))


def _fourier_lr(cell, omega):
    # Eq. (9) with gamma = 1/(4 omega^2), summing out to exp(-64).
    _, _, g2 = sphere(cell, np.zeros(3), (16 * omega) ** 2)
    g2 = g2[g2 > 0]
    return 2 * omega / np.sqrt(np.pi) - 4 * np.pi / abs(np.linalg.det(cell)) * np.sum(
        np.exp(-g2 / (4 * omega ** 2)) / g2)


def _image_sr(cell, omega):
    # Poisson summation of erfc(omega*r)/r: subtract all non-self images
    # from the integral. The G=0 Fourier value alone is not the correction.
    _, _, r2 = sphere(reciprocal(cell), np.zeros(3), (8 / omega) ** 2)
    r = np.sqrt(r2[r2 > 0])
    return np.pi / (abs(np.linalg.det(cell)) * omega ** 2) - np.sum(erfc(omega * r) / r)


def _pair_grid(ma, mb, dk, basis):
    """Signed Miller differences m_b - m_a in their own box, without wrapping or folding dk."""
    lo = mb.min(0) - ma.max(0)
    shape = mb.max(0) - ma.min(0) - lo + 1
    stride = np.array([shape[1] * shape[2], shape[2], 1])
    bins = ((mb - lo) @ stride - (ma @ stride)[:, None]).ravel()
    q = (np.indices(shape).reshape(3, -1).T + lo + dk) @ basis
    return bins, np.einsum('ij,ij->i', q, q)


def _pair_spectrum(ma, ca, mb, cb, dk, basis):
    """Sum |<a,i|exp(-iQ.r)|b,j>|^2 over ordered occupied i,j for each nonzero Q."""
    bins, q2 = _pair_grid(ma, mb, dk, basis)
    power = np.zeros_like(q2)
    for a in ca.conj():
        for b in cb:
            products = np.multiply.outer(a, b).ravel()
            for component in (products.real, products.imag):
                power += np.bincount(bins, component, minlength=power.size) ** 2
    keep = (q2 > 0) & (power > 0)
    return q2[keep], power[keep]


@pytest.mark.parametrize("gamma,packed,batch", [(True, 1, 1), (True, 1, 2), (True, 1, 3),
                                                (True, 0, 3), (False, 0, 2)])
def test_rectangular_lr_trial_action(gamma, packed, batch):
    # Identical real Gamma inputs in the packed and complex engines: three
    # trials give a partial batch at B=2 and an unpaired product at B=3.
    # The shifted mesh has no time-reversal partner for either point.
    kpts = np.zeros((1, 3)) if gamma else np.array([[.11, .07, 0.], [.61, .07, 0.]])
    rng = np.random.default_rng(42)
    with System(**util.silicon(), ecut=3., nbands=7, kpts=kpts, real_gamma=packed,
                fft_batch=batch, precision="double", rho_real_fft=1) as s:
        k, weights = s.kpoints
        m = [s.array("sphere_miller", np.int32, (s.npw(a), 3), a) for a in range(s.nk)]
        psi = np.zeros((s.nk, 7, s.npw_pad), complex)
        for a, ma in enumerate(m):
            # Orthonormal translated PW packets; real in space at Gamma.
            p = np.exp(2j * np.pi * (rng.random((7, 3)) @ ma.T))
            gram = p @ p.conj().T
            psi[a, :, :len(ma)] = np.linalg.solve(np.linalg.cholesky(gram.real if gamma else gram), p)
        mix = rng.normal(size=(s.nk, 3, 7))
        if not gamma:
            mix = mix + 1j * rng.normal(size=mix.shape)
        mix[:, 0, 4:] = 0  # one entirely occupied trial, two nonorthogonal occupied/virtual mixtures
        v = mix @ psi
        hv = psi[:, 4:].copy()  # additive action, not an overwrite
        buf = np.concatenate((psi.ravel(), v.ravel(), hv.ravel()))
        got = s.op("exchange_trials", buf, complex, hv.shape)

        # For each source i and trial j build conj(psi_i) v_j at every Q.
        # Scatter back through the same Miller differences to every output
        # plane wave, not just the supplied span. Q=0 is deliberately absent.
        bmat = reciprocal(s.cell)
        scale = 4 * np.pi / abs(np.linalg.det(s.cell))
        for a, ma in enumerate(m):
            for b, mb in enumerate(m):
                bins, q2 = _pair_grid(mb, ma, k[a] - k[b], bmat)
                w = np.zeros_like(q2)
                x = q2[q2 > 0]
                w[q2 > 0] = weights[b] * scale * np.exp(-x / (4 * .42 ** 2)) / x
                for src in psi[b, :4, :len(mb)]:
                    for j, trial in enumerate(v[a, :, :len(ma)]):
                        coeff = np.multiply.outer(src.conj(), trial).ravel()
                        rho = (np.bincount(bins, coeff.real, minlength=w.size)
                               + 1j * np.bincount(bins, coeff.imag, minlength=w.size))
                        hv[a, j, :len(ma)] -= src @ (w * rho)[bins].reshape(len(mb), len(ma))
        np.testing.assert_allclose(got, hv, atol=2e-12, rtol=0)


def _spectrum(s, psi, nocc, change_gauge=False):
    """Explicit plane-wave pairs; two spins cancel the exchange factor 1/2."""
    kpts, weights = s.kpoints
    basis = reciprocal(s.cell)
    m = [s.array("sphere_miller", np.int32, (s.npw(k), 3), k) for k in range(s.nk)]
    c = [psi[k, :nocc, :len(mk)] for k, mk in enumerate(m)]
    if change_gauge:
        # An alternative representation of exactly the same occupied projector:
        # rotate bands unitarily and shift one Bloch vector by a reciprocal vector.
        indices = np.arange(nocc)
        u = np.exp(2j * np.pi * np.outer(indices, indices) / nocc) / np.sqrt(nocc)
        c[0] = u @ c[0]
        kpts[0] += [1, -2, 0]
        m[0] -= [1, -2, 0]
    terms = []
    for a, ka in enumerate(kpts):
        for b, kb in enumerate(kpts):
            q2, power = _pair_spectrum(m[a], c[a], m[b], c[b], kb - ka, basis)
            terms.append((q2, weights[a] * weights[b] * power / q2))
    q2, coeff = map(np.concatenate, zip(*terms))
    return q2, -4 * np.pi / abs(np.linalg.det(s.cell)) * coeff


def _compare(s, scf, mesh, omegas, change_gauge=False):
    nocc = np.count_nonzero(scf["occupations"][0])
    shape = (s.nk, s.get_i("nbands"), s.npw_pad)
    psi = s.array("psi", np.complex128, shape)
    q2, coeff = _spectrum(s, psi, nocc, change_gauge)
    supercell = np.diag(mesh) @ s.cell
    full = _madelung(supercell)
    results = []
    for omega in omegas:
        got = s.exx(omega=omega)
        assert got["nk"] == np.prod(mesh) and got["nocc"] == nocc
        assert abs(got["gap"] - scf["gap"]) < 1e-12
        if omega == 0:
            assert got["chi_lr"] == got["e_x_lr"] == 0
            lr, sr = 0., full
            regular = (coeff.sum(), 0., coeff.sum())
        else:
            # Independently sum *both* corrections at physical omega. Use the
            # rapidly converging representation alone at each extreme.
            if omega <= 1:
                lr = _fourier_lr(supercell, omega)
            if omega >= .08:
                sr = _image_sr(supercell, omega)
            if omega > 1:
                lr = full - sr
            elif omega < .08:
                sr = full - lr
            assert abs(lr + sr - full) < 2e-12
            x = -q2 / (4 * omega ** 2)
            regular = (coeff.sum(), (coeff * np.exp(x)).sum(), (coeff * -np.expm1(x)).sum())
        chi = np.array([full, lr, sr])
        np.testing.assert_allclose([got[k] for k in CORRECTION], chi, atol=2e-12, rtol=0)
        np.testing.assert_allclose([got[k] for k in ENERGY], regular - nocc * chi, atol=1e-10, rtol=0)
        assert abs(got["e_x"] - got["e_x_lr"] - got["e_x_sr"]) < 1e-12
        results.append(got)
    np.testing.assert_array_equal(s.array("psi", np.complex128, shape), psi)
    return results


@pytest.mark.parametrize("mesh,shift", [((2, 1, 1), (0, 0, 0)), ((2, 2, 2), (1, 1, 1))])
def test_full_mesh_matches_direct_miller_convolution(mesh, shift):
    # For 9 Ha in this primitive cell the shifted spheres reach opposite
    # sides of a Nyquist plane. Neither dropping terms outside the unshifted
    # rho sphere nor always taking the same signed FFT representative works.
    with System(**util.silicon(displace=.004), ecut=9., xc="pbe", nbands=8, kmesh=mesh, kshift=shift,
                fft_batch=3, real_gamma=0, precision="double") as s:
        scf = s.scf(**TIGHT)
        assert scf["converged"] and scf["gap"] > 0
        before = s.forces()["forces"]
        _compare(s, scf, mesh, (.106, .42), change_gauge=not any(shift))
        assert s.get_d("energy") == scf["energy"]
        np.testing.assert_allclose(s.forces()["forces"], before, atol=1e-12, rtol=0)


def test_explicit_mesh_on_a_skew_cell_with_nonminimal_fft():
    st = util.silicon(displace=.006)
    st["cell"] = st["cell"] @ np.array([[1., .013, 0.], [0., 1., -.01], [.021, 0., 1.]])
    # Reversed order, and one k-point given in a neighbouring Brillouin zone.
    k = np.array([[.75, 0., 0.], [.25, 0., 0.]])
    with System(**st, ecut=9., nbands=8, kpts=k, real_gamma=0, fft1=24, fft2=25, fft3=27, fft_batch=5) as s:
        scf = s.scf(**TIGHT)
        assert scf["converged"] and scf["gap"] > 0
        _compare(s, scf, (2, 1, 1), (.42,))


def _hydrogen(length, frac):
    return dict(cell=length * np.eye(3), species=[util.upf("H")], atom_species=[0, 0], frac=frac)


def test_cubic_madelung_and_limits_for_one_occupied_band():
    # One real orbital also exercises the unpaired final lane at Gamma.
    length = 8.
    st = _hydrogen(length, [[.5, .5, .4125], [.5, .5, .5875]])
    with System(**st, ecut=9., nbands=5, real_gamma=0, precision="double") as s:
        scf = s.scf(**TIGHT)
        assert scf["converged"]
        zero, small, middle, large = _compare(s, scf, (1, 1, 1), (0., 1e-5, .42, 1e4))
        assert abs(length * zero["chi"] - 2.837297479480619) < 1e-11
        assert abs(small["e_x_lr"] + 2e-5 / np.sqrt(np.pi)) < 1e-13
        assert abs(large["chi_sr"] * 1e8 - np.pi / length ** 3) < 1e-10
        assert zero["e_x"] < large["e_x_lr"] < middle["e_x_lr"] < small["e_x_lr"] < 0
    with System(**st, ecut=9., nbands=5, real_gamma=1, precision="double", fft_batch=3) as s:
        assert s.scf(**TIGHT)["converged"]
        got = s.exx()
        for key in ENERGY:
            assert abs(got[key] - middle[key]) < 2e-8


@pytest.mark.parametrize("nz", [25, 30])
def test_gamma_single_pair_batch_in_skew_vacuum_cell(nz):
    # Three tilted H2 molecules: an odd occupied count and off-diagonal pairs
    # even with one transform per batch. At nz=25, z=12 is a physical pair
    # frequency, not a self-conjugate Nyquist plane as on an even grid.
    cell = np.array([[8., .12, -.18], [.21, 8.3, .11], [.08, -.19, 9.1]])
    frac = [[.22, .21, .22], [.23, .24, .37], [.69, .27, .61],
            [.77, .39, .68], [.39, .72, .46], [.52, .78, .54]]
    build = dict(cell=cell, species=[util.upf("H")], atom_species=[0] * 6, frac=frac,
                 ecut=9., nbands=7, fft1=24, fft2=24, fft3=nz, fft_batch=1, precision="double")
    with System(**build, real_gamma=0) as s:
        scf = s.scf(**TIGHT)
        assert scf["converged"]
        ref, = _compare(s, scf, (1, 1, 1), (.42,))
    with System(**build, real_gamma=1) as s:
        assert s.scf(**TIGHT)["converged"]
        got = s.exx(omega=.42)
        assert got["fft_batch"] == 1 and got["nocc"] == 3
        np.testing.assert_allclose([got[k] for k in ENERGY], [ref[k] for k in ENERGY], atol=2e-8, rtol=0)


def test_gamma_packing_and_current_scf_state():
    st = util.silicon(displace=.01)
    build = dict(ecut=10., nbands=8, fft_batch=3, precision="double")
    with System(**st, **build, real_gamma=0) as s:
        with pytest.raises(LoupDFTError, match="EXX:.*converged"):
            s.exx()
        assert not s.scf(scf_max_iter=1)["converged"]
        with pytest.raises(LoupDFTError, match="EXX:.*converged"):
            s.exx()
        scf = s.scf(**TIGHT)
        assert scf["converged"]
        ref, = _compare(s, scf, (1, 1, 1), (.42,))
        for bad in (-.1, np.inf, np.nan):
            with pytest.raises(LoupDFTError, match="EXX:.*omega"):
                s.exx(omega=bad)
        s.set_positions(util.silicon(displace=.012)["frac"])
        with pytest.raises(LoupDFTError, match="EXX:.*converged"):
            s.exx()
    with System(**st, **build, real_gamma=1) as s:
        assert s.scf(**TIGHT)["converged"]
        f = s.forces()["forces"]
        got = s.exx()
        for key in ENERGY:
            assert abs(got[key] - ref[key]) < 2e-8
        np.testing.assert_allclose(s.forces()["forces"], f, atol=1e-12, rtol=0)
        # A rejected input has not changed the geometry; a failed SCF, by
        # contrast, must not leave the previous converged solve visible.
        with pytest.raises(ValueError, match="positions"):
            s.set_positions(s.frac[:1])
        assert abs(s.exx()["e_x"] - got["e_x"]) < 1e-12
        with pytest.raises(LoupDFTError, match="unknown smearing"):
            s.scf(smearing="invalid")
        with pytest.raises(LoupDFTError, match="EXX:.*converged"):
            s.exx()


@pytest.mark.parametrize("options,reason", [
    (dict(nbands=4), "empty"),
    (dict(nspin=2, fixed_moment=0.), "one spin"),
    (dict(smearing="fermi-dirac", smearing_width=.025, nbands=14), "fixed occupations"),
    (dict(kmesh=(2, 2, 2), symmetry=True), "mesh"),
    (dict(kpts=[[0., 0., 0.], [.25, 0., 0.]]), "mesh"),
    (dict(kpts=[[0., 0., 0.], [.5, 0., 0.]], weights=[.4, .6]), "mesh"),
    (dict(kmesh=(2, 1, 1), k_window=1), "resident"),
])
def test_rejects_unsupported_converged_states(options, reason):
    build = dict(ecut=9., nbands=8, real_gamma=0)
    with System(**util.silicon(), **{**build, **options}) as s:
        assert s.scf(**TIGHT)["converged"]
        with pytest.raises(LoupDFTError, match="EXX:.*" + reason):
            s.exx()


def test_paw_needs_augmentation_not_plain_exchange():
    st = util.silicon(a=10.26)
    st["species"] = [util.upf("Si_paw")]
    with System(**st, ecut=15., ecut_rho=60., nbands=8, xc="pbe_qe") as s:
        assert s.scf(**TIGHT)["converged"]
        with pytest.raises(LoupDFTError, match="EXX:.*norm-conserving"):
            s.exx()


def test_indirect_band_overlap_is_not_an_insulator():
    # Compressed bcc hydrogen: the two-atom cell folds the nearly free band.
    # Avoid symmetry degeneracies by offsetting the mesh from X and R.
    st = _hydrogen(2.8, [[0., 0., 0.], [.5, .5, .5]])
    k, _ = util.monkhorst_pack(1, 2, 2)
    with System(**st, ecut=12., nbands=5, real_gamma=0, kpts=k + [.44, -.04, -.03]) as s:
        scf = s.scf(**TIGHT)
        assert scf["converged"] and scf["gap"] < 0
        levels = scf["eigenvalues"]
        assert np.all(levels[:, 1] > levels[:, 0])
        with pytest.raises(LoupDFTError, match="EXX:.*gap"):
            s.exx()
