"""Run on a workstation with LOUPDFT_LIB set to the v9 build.

Analytic readout tests call C++ host functions only. Spatial GIAO and SCF tests also require a GPU.
"""

import numpy as np
import pytest
from scipy.integrate import quad_vec

from loupdft.molecular_nmr import ALPHA, giao_shielding, shielding
from loupdft.tenxc_v9_magnetic import (
    MagneticModel, MagneticProbes, magnetic_correction, magnetic_observations,
)


PPM = 1e6 * ALPHA**2


@pytest.fixture(scope="module", autouse=True)
def native_magnetic_library():
    from loupdft._lib import lib_path
    if not lib_path().is_file():
        pytest.fail("Run on a workstation with LOUPDFT_LIB pointing to the v9 libloupdft.so")


def _reference_field(r, exponent, zeta):
    # Fourier-space transverse projection of a Gaussian dipole onto divergence-free
    # fields: integrate the resulting real-space Gaussian over inverse length.
    a = exponent if zeta == 0 else 1 / (1 / exponent + 1 / zeta)
    rr = np.outer(r, r)

    def integrand(u):
        t = u*u * np.dot(r, r)
        return 8*u*u/np.sqrt(np.pi) * np.exp(-t) * ((1-t)*np.eye(3) + u*u*rr)

    return quad_vec(integrand, 0., np.sqrt(a), epsabs=1e-14)[0]


def test_frozen_response_mixed_energy_derivative():
    # Non-symmetric C catches [B,mu] transpositions; include exact contact and near-contact limits.
    xyz = np.array([[.4, -.1, .2]])
    probes = MagneticProbes(xyz + [[0., 0., 0.], [1e-6, -2e-6, 3e-6], [-.3, .7, .4], [2., .2, .4]],
                            [0., .6, 0., 1.7])
    c = np.array([[1., .3, -.7], [.8, .2, .1], [.12, 0., .31]])
    d = np.diag([.2, -.3, .4])
    got = magnetic_correction(xyz, probes, c[None], d[None], p=1.2, q=.2)
    for i, (r, z) in enumerate(zip(probes.centres - xyz, probes.zeta)):
        tp = _reference_field(r, 1.2, z)
        tq = _reference_field(r, .2, z)

        def energy(b, m):
            h = (tp - tq) @ m
            low = b + tq @ m
            return h @ c @ low + .5 * low @ d @ low

        expected = np.empty((3, 3))
        for x, b in enumerate(np.eye(3)):
            for y, m in enumerate(np.eye(3)):
                expected[x, y] = (energy(b, m) - energy(-b, m) - energy(b, -m) + energy(-b, -m)) / 4
        np.testing.assert_allclose(got[i], PPM * expected, atol=3e-12, rtol=2e-12)


def test_compensation_broad_limits_and_susceptibility_tail():
    xyz = np.zeros((1, 3))
    probes = MagneticProbes([[.7, .3, .8], [.7, .3, .8], [0., 0., 100.]], [1e-9, .25e-9, 0.])
    unit = np.eye(3)[None]
    local = magnetic_correction(xyz, probes, unit, None)
    long = magnetic_correction(xyz, probes, None, unit)
    np.testing.assert_allclose(long[2], PPM * np.diag([-1., -1., 2.]) / 100**3, rtol=2e-14)
    np.testing.assert_allclose(local[2], 0., atol=1e-20)
    assert np.trace(local[1]) / np.trace(local[0]) == pytest.approx(1/32, rel=1e-7)
    assert np.trace(long[1]) / np.trace(long[0]) == pytest.approx(1/8, rel=1e-7)
    np.testing.assert_allclose(long[0] / (1e-9)**1.5, PPM * (8/3/np.sqrt(np.pi)) * np.eye(3), atol=2e-6)


def test_local_maps_covariant_and_calibratable():
    rng = np.random.default_rng(3491)
    xyz = rng.normal(size=(4, 3))
    obs = MagneticProbes(rng.normal(size=(5, 3)), [0., .1, 5., .3, .7])
    charges = np.array([1., 6., 7., 8.])
    sources = {z: rng.normal(size=(4, 3, 3)) for z in [0., 1.5, .3]}
    features = magnetic_observations(xyz, charges, sources)
    plan = MagneticModel(compensated=dict(isotropic=0., charge=0., coordination=0., anisotropy=0., current=0.),
                         susceptibility=dict(point=0., current=0.))
    coeff = np.array([.5, .3, .1, -.02, .08, .02, -.03])
    fitted = plan.with_coefficients(coeff)
    delta, chi = fitted.predict(xyz, obs, features)
    np.testing.assert_allclose(plan.design(xyz, obs, features) @ coeff, delta, atol=1e-12)
    online, online_chi = fitted.readout(xyz, charges, obs, sources)
    np.testing.assert_allclose(online, delta, atol=1e-12)
    np.testing.assert_allclose(online_chi, chi, atol=1e-14)
    np.testing.assert_allclose(chi, chi.T, atol=1e-15)
    rot = np.eye(3) - 2*np.outer([1., 2., 3.], [1., 2., 3.]) / 14
    perm = [3, 0, 2, 1]
    shift = [21., -35., -18.]
    rx = xyz[perm] @ rot.T + shift
    rp = MagneticProbes(obs.centres @ rot.T + shift, obs.zeta)
    rs = {z: rot @ val[perm] @ rot.T for z, val in sources.items()}
    rd, rc = fitted.predict(rx, rp, magnetic_observations(rx, charges[perm], rs))
    np.testing.assert_allclose(rd, rot @ delta @ rot.T, atol=3e-12)
    np.testing.assert_allclose(rc, rot @ chi @ rot.T, atol=1e-14)


def test_current_normalization_and_missing_source():
    xyz = np.zeros((1, 3))
    sigma = np.arange(9.).reshape(1, 3, 3)
    model = MagneticModel(compensated={'current': 1.})
    probes = MagneticProbes(xyz)
    features = magnetic_observations(xyz, [2], {model.p: 3*sigma, model.q: 2*sigma})
    delta, chi = model.predict(xyz, probes, features)
    np.testing.assert_allclose(delta, sigma, atol=1e-13)
    np.testing.assert_array_equal(chi, np.zeros((3, 3)))
    with pytest.raises(ValueError, match='current'):
        model.predict(xyz, probes, magnetic_observations(xyz, [2], {0.: sigma}))
    with pytest.raises(ValueError, match='zeta'):
        MagneticProbes(xyz, [0., 1.])


def test_native_close_widths_and_inactive_features():
    # Adjacent representable exponents: subtracting the individual kernels or
    # taking a naive power difference loses the self amplitude.
    xyz = np.zeros((1, 3))
    probes = MagneticProbes([[0., 0., 0.], [1e-8, .0, .0], [.2, -.8, .3]], [0., 0., 1e-9])
    point = np.arange(1., 10.).reshape(1, 3, 3)
    model = MagneticModel(p=np.nextafter(.4, 1.), q=.4, compensated={'point': 1., 'current': 0.})
    delta, _ = model.readout(xyz, [2], probes, {0.: point})
    np.testing.assert_allclose(delta[:2], np.repeat(point, 2, axis=0), rtol=2e-14)
    np.testing.assert_allclose(delta[2] / (1e-9/.4)**2.5, point[0], rtol=2e-8)
    features = magnetic_observations(xyz, [2], {0.: point}, p=model.p, q=model.q)
    column = MagneticModel(p=model.p, q=model.q, compensated={'point': 1.}).design(xyz, probes, features)
    np.testing.assert_allclose(column[..., 0], delta, atol=0., rtol=2e-14)


def test_native_readout_matches_all_feature_columns():
    rng = np.random.default_rng(5509)
    xyz = rng.normal(size=(6, 3))
    charges = [1., 6., 1., 7., 8., 1.]
    probes = MagneticProbes(np.vstack((xyz[:2], [1., 2., 3.], [0., 0., 50.])), [0., .3, 1.2, 0.])
    sources = {z: rng.normal(size=(6, 3, 3)) for z in [0., 1.5, .3]}
    features = magnetic_observations(xyz, charges, sources)
    model = MagneticModel(compensated=dict.fromkeys(features, 0.), susceptibility=dict.fromkeys(features, 0.))
    coeff = rng.normal(size=12)
    online, chi = model.with_coefficients(coeff).readout(xyz, charges, probes, sources)
    expected = model.design(xyz, probes, features) @ coeff
    np.testing.assert_allclose(online, expected, atol=2e-12, rtol=1e-12)
    d = sum(w * f.sum(axis=0) for w, f in zip(coeff[6:], features.values()))
    np.testing.assert_allclose(chi, -.5 * (d + d.T), atol=2e-14)


def test_mixed_spatial_probes_libcint():
    from pyscf import df, gto
    from loupdft.gto import DensityFit

    mol = gto.M(atom='H .2 .3 -.1; F .1 .1 .8', basis='6-31g', verbose=0)
    fit = DensityFit(mol, df.addons.make_auxmol(mol, 'def2-universal-jkfit'), grid_gib=0)
    rng = np.random.default_rng(23)
    a = rng.normal(size=(4, mol.nao, mol.nao))
    dm = a[0] + a[0].T
    d1 = a[1:] - a[1:].transpose(0, 2, 1)
    # Span more than one device batch to catch zeta/coordinate offset errors.
    probes = MagneticProbes(rng.normal(size=(130, 3)), np.resize([.3, 1.7, 0.], 130))
    dia, para = fit.giao_nuclei(dm.T, np.asfortranarray(d1), probes=probes)
    for i in [0, 1, 2, 127, 128, 129]:
        with mol.with_rinv_origin(probes.centres[i]), mol.with_rinv_zeta(probes.zeta[i]):
            op = mol.intor('int1e_prinvxp', 3)
            dia0 = mol.intor('int1e_giao_a11part', 9).reshape(3, 3, mol.nao, mol.nao)
            dia1 = mol.intor('int1e_a01gp', 9).reshape(dia0.shape)
        ref = np.einsum('xyuv,vu->xy', dia0, dm)
        ref += np.einsum('xyuv,vu->xy', dia1, dm) - np.eye(3) * np.trace(ref)
        np.testing.assert_allclose(dia[i], ref, atol=3e-10)
        np.testing.assert_allclose(para[i], np.einsum('yuv,xvu->xy', op, d1), atol=3e-10)


def test_native_fused_probes_and_model(monkeypatch):
    monkeypatch.setenv('LOUPDFT_GTO_GPU_CPHF', '1')
    monkeypatch.setenv('LOUPDFT_CPHF_F32', '0')
    model = MagneticModel(compensated={'point': .03, 'current': .08}, susceptibility={'anisotropy': .02})
    xyz = [[.2, .3, -.1], [.1, .1, .8]]
    targets = MagneticProbes([[.5, -.8, .3], [0., .1, -.2], [.5, -.8, .3]], [.4, 0., .4])
    sigma, iso, mf = shielding(['H', 'F'], xyz, basis='6-31g', grid_level=1, device='native',
                               probes=targets, magnetic=model, return_mf=True)
    detailed, parts = giao_shielding(mf, probes=targets, magnetic=model, return_parts=True)
    assert parts['timings']['cphf_gpu']
    mag = parts['magnetic']
    np.testing.assert_allclose(detailed, sigma, atol=2e-6)
    np.testing.assert_allclose(iso, np.trace(detailed, axis1=1, axis2=2)/3, atol=2e-6)
    np.testing.assert_allclose(sigma[0], sigma[2], atol=1e-10)
    np.testing.assert_allclose(sigma - mag['base'], mag['design'] @ model.coefficients, atol=2e-6)
    np.testing.assert_allclose(mag['base'], parts['dia'] + parts['para'], atol=1e-10)
    # Independent host-CG and scalar-exponent path on the same converged orbitals.
    monkeypatch.setenv('LOUPDFT_GTO_GPU_CPHF', '0')
    for width in [0., model.p, model.q]:
        with mf.mol.with_rinv_zeta(width):
            reference = giao_shielding(mf)
        np.testing.assert_allclose(mag['source_shieldings'][width], reference, atol=2e-4, rtol=1e-6)


def test_native_uks_orbital_probe_shapes():
    probes = MagneticProbes([[0., 0., 0.], [0., 0., 0.], [.2, .5, -.8]], [0., .8, 0.])
    sigma, iso, mf = shielding(['Li'], [[0., 0., 0.]], spin=1, basis='6-31g', grid_level=1,
                               device='native', probes=probes, return_mf=True)
    np.testing.assert_allclose(sigma[:1], giao_shielding(mf), atol=1e-5)
    assert sigma.shape == (3, 3, 3) and iso.shape == (3,)
    assert abs(iso[0] - iso[1]) > 1e-3
    with pytest.raises(ValueError, match='closed-shell'):
        giao_shielding(mf, probes=probes, magnetic=MagneticModel(compensated={'point': .03}))


def test_v8_relaxed_displaced_probe_translation():
    from pyscf import gto
    from loupdft.tenxc_v7 import TenXCV7

    def evaluate(shift):
        xyz = np.array([[0., 0., 0.], [0., 0., 1.73]]) + shift
        mol = gto.M(atom=list(zip(['H', 'F'], xyz)), unit='Bohr', basis='6-31g', verbose=0)
        probes = MagneticProbes(np.vstack((xyz, xyz[1], shift + [.3, .5, .4])), [0., 0., .6, .3])
        with TenXCV7.v8(mol, for_response=True, lr_compress=0., single_switch=None,
                        grid_level=2, dyson_grid_level=1, conv_tol=1e-11) as tx:
            return tx.giao_shielding(use_thc=False, probes=probes, return_parts=True)

    sigma, parts = evaluate(np.zeros(3))
    shifted, shifted_parts = evaluate(np.array([1.3, -2.1, .7]))
    assert np.linalg.norm(parts['corr'][3]) > 1e-6
    assert np.linalg.norm(parts['corr'][1] - parts['corr'][2]) > 1e-6
    np.testing.assert_allclose(shifted, sigma, atol=2e-4, rtol=1e-6)
    np.testing.assert_allclose(shifted_parts['corr'], parts['corr'], atol=2e-4, rtol=1e-6)
