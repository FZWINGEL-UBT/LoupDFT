"""Closed-shell common RI support, physical window, and true response residuals."""

import numpy as np
import pytest
from pyscf import gto

from loupdft._lib import LoupDFTError
from loupdft.molecular_nmr import shielding
from loupdft.tenxc_v7 import TenXCV7
from loupdft.tenxc_v10_solver import solve_response


@pytest.mark.parametrize('xc,basis,reference_basis', [
    ('tenxc-v10', None, 'pcSseg-2'),
    ('tenxc_v10', 'pcSseg-3', 'pcSseg-3'),
    ('tenxc-v10', ['pcSseg-2', 'pcSseg-3', 'pcSseg-3'], {'O': 'pcSseg-2', 'H': 'pcSseg-3'}),
], ids=['default', 'larger', 'larger-on-hydrogen'])
def test_v10_shielding_orbital_basis(xc, basis, reference_basis):
    xyz = [[0., 0., .11], [0., .76, -.47], [0., -.76, -.47]]
    options = {} if basis is None else dict(basis=basis)
    mol = gto.M(atom='O 0 0 .11; H 0 .76 -.47; H 0 -.76 -.47', unit='Angstrom',
                basis=reference_basis, verbose=0)
    sigma, iso, tx = shielding(list('OHH'), xyz, xc=xc, device='native', return_mf=True, **options)
    with tx:
        assert tx.converged and tx.result.n_iter > 0
        assert tx.fit_j is not None
        # The per-atom interface decorates element labels to distinguish bases.
        def orbitals(m):
            return [(i, m.atom_pure_symbol(i), shell, component)
                    for i, _, shell, component in m.ao_labels(fmt=False)]

        assert orbitals(tx.mol) == orbitals(mol)
        np.testing.assert_allclose(tx.mol.intor_symmetric('int1e_ovlp'), mol.intor_symmetric('int1e_ovlp'))
        energy, cycles = tx.e_tot, tx.result.n_iter
        assert energy != tx.e_scf
    assert tx.fit_j is None
    with TenXCV7.v10(mol, auxbasis='def2-universal-jkfit', conv_tol=1.e-10, conv_tol_grad=1.e-7) as ref:
        ref.run_scf_only()
        expected = ref.giao_shielding(tol=1.e-9, max_cycle=80)
        assert ref.mol is mol and ref.result.n_iter == cycles
        np.testing.assert_allclose(energy, ref.e_tot, atol=1.e-9, rtol=0.)
    assert sigma.shape == (3, 3, 3) and np.isfinite(sigma).all()
    np.testing.assert_allclose(sigma, expected, atol=1.e-6, rtol=0.)
    np.testing.assert_allclose(iso, expected.trace(axis1=1, axis2=2) / 3, atol=1.e-6, rtol=0.)


@pytest.mark.parametrize('name', ['pcSseg-2', 'pcSseg-3'])
def test_v10_shielding_pcsseg_contractions(name):
    """Every published H–Kr contraction must match PySCF's single-element lookup."""
    from pyscf.data.elements import ELEMENTS
    from loupdft.molecular_nmr import _v10_pcsseg_basis

    elements = ELEMENTS[1:37]
    basis = _v10_pcsseg_basis(name, elements)
    if basis is None:
        pytest.skip('installed basis alias or file takes precedence over BSE')
    for el in elements:
        assert basis[el] == gto.basis.load(name, el)


def test_v10_shielding_respects_local_basis_file(tmp_path, monkeypatch):
    import basis_set_exchange as bse

    monkeypatch.chdir(tmp_path)
    name = 'pcSseg-2'
    (tmp_path / name).write_text(bse.get_basis('6-31g', elements=['H', 'F'], fmt='nwchem'))
    xyz = [[0., 0., 0.], [0., 0., .917]]
    mol = gto.M(atom='H 0 0 0; F 0 0 .917', basis=name, verbose=0)
    _, _, tx = shielding(['H', 'F'], xyz, xc='tenxc-v10', device='native', grid_level=1, return_mf=True)
    with tx:
        assert tx.mol.nao == mol.nao == 11
        np.testing.assert_array_equal(tx.mol.intor_symmetric('int1e_ovlp'), mol.intor_symmetric('int1e_ovlp'))


def test_v10_shielding_rejects_ecp():
    with pytest.raises(ValueError, match='all-electron'):
        shielding(['H', 'I'], [[0., 0., 0.], [0., 0., 1.61]], xc='tenxc-v10', device='native', basis='def2-svp')


def test_v10_shielding_charged_mixed_basis_probes():
    from pyscf import df
    from loupdft.tenxc_v9_magnetic import MagneticProbes

    xyz = [[0., 0., .14], [.96, 0., -.12], [-.46, .83, -.12], [-.46, -.81, -.12]]
    probes = MagneticProbes([[.3, .2, .5], [0., -.3, .1]], [.8, 0.])
    sigma, iso = shielding(list('OHHH'), xyz, xc='tenxc-v10', device='native', charge=1,
                           basis=['6-31g', '6-31g', 'cc-pvdz', '6-31g'], auxbasis='etb',
                           grid_level=1, probes=probes)
    mol = gto.M(atom=list(zip(['O', 'H', 'H1', 'H'], xyz)), charge=1, verbose=0,
                basis={'O': '6-31g', 'H': '6-31g', 'H1': gto.basis.load('cc-pvdz', 'H')})
    original = mol._env.copy()
    with TenXCV7.v10(mol, auxbasis=df.aug_etb(mol), grid_level=1, conv_tol=1.e-10, conv_tol_grad=1.e-7) as tx:
        tx.run_scf_only()
        expected = tx.giao_shielding(probes=probes)
        assert tx.mol is mol
    np.testing.assert_array_equal(mol._env, original)
    assert sigma.shape == (2, 3, 3)
    np.testing.assert_allclose(sigma, expected, atol=1.e-6, rtol=0.)
    np.testing.assert_allclose(iso, expected.trace(axis1=1, axis2=2) / 3, atol=1.e-6, rtol=0.)


def test_v10_shielding_releases_unreturned_fit(monkeypatch):
    closed = []
    close = TenXCV7.close

    def track_close(tx):
        if tx.fit_j is not None:  # build() also resets an empty engine before allocating.
            closed.append(tx)
        close(tx)

    monkeypatch.setattr(TenXCV7, 'close', track_close)
    opts = dict(xc='tenxc-v10', device='native', basis='6-31g', grid_level=1)
    xyz = [[0., 0., 0.], [0., 0., .917]]
    with pytest.raises(RuntimeError, match='SCF did not converge'):
        shielding(['H', 'F'], xyz, return_mf=True, scf_options={'max_cycle': 1}, **opts)
    assert len(closed) == 1 and closed[0].fit_j is None
    sigma, iso = shielding(['H', 'F'], xyz, **opts)
    assert len(closed) == 2 and closed[1].fit_j is None
    np.testing.assert_allclose(iso, sigma.trace(axis1=1, axis2=2) / 3)


@pytest.mark.parametrize('options,match', [
    (dict(device='cpu'), 'native'), (dict(device='gpu'), 'native'), (dict(auxbasis=None), 'auxiliary'),
    (dict(spin=2), 'spin'), (dict(temperature=298.), 'temperature'), (dict(dm0=object()), 'dm0'),
    (dict(magnetic=object()), 'magnetic'), (dict(loop=object()), 'loop'),
    (dict(solvent=object()), 'solvent'), (dict(embedding=object()), 'embedding'),
    (dict(scf_options={'gpus': [0, 1]}), 'gpus'), (dict(scf_options={'use_thc': True}), 'use_thc'),
])
def test_v10_shielding_rejects_incompatible_options(options, match):
    opts = dict(xc='tenxc-v10', device='native', basis='6-31g')
    with pytest.raises(ValueError, match=match):
        shielding(['H', 'F'], [[0., 0., 0.], [0., 0., .917]], **(opts | options))


def test_v10_residual_correction_retains_axes_and_budget():
    # A restart from zero requires two exact iterations, but after four
    # mixed corrections only one unresolved eigenvector remains.
    mol = gto.M(atom='H 0 0 0; H 0 0 .742', basis='6-31g', verbose=0)
    with TenXCV7.v10(mol, auxbasis='def2-universal-jkfit', for_response=True) as tx:
        tx.run_scf_only()
        a = np.diag([1., 2.])
        approx = np.diag([1., 2. / .99])
        rhs = np.array([[[1.], [1.]], [[1.e-190], [0.]], [[0.], [0.]]])
        opts = dict(fits=(tx.fit_x,), stage='cphf', timings={}, inner_apply=lambda x: approx @ x)
        with pytest.raises(RuntimeError, match='exhausted'):
            solve_response(lambda x: a @ x, rhs, np.ones((2, 1)), 1.e-9, 5, **opts)
        u, it = solve_response(lambda x: a @ x, rhs, np.ones((2, 1)), 1.e-9, 6, **opts)
        assert it <= 6
        np.testing.assert_allclose(a @ u, rhs, rtol=1.e-9, atol=0.)
        # The remaining single eigenvector is resolved by a scalar
        # secant, but the original full operator still certifies the step.
        z_rhs = np.array([[[0.], [1.]]])
        z, _ = solve_response(lambda x: a @ x, z_rhs, np.ones((2, 1)), 1.e-9, 2,
                              **(opts | dict(stage='zvec_real')))
        np.testing.assert_allclose(a @ z, z_rhs, rtol=1.e-9, atol=0.)
        # An overshooting mixed solve must not contaminate the exact step.
        opts['inner_apply'] = lambda x: .25 * x
        u, _ = solve_response(lambda x: x, rhs, np.ones((2, 1)), 1.e-9, 2, **opts)
        np.testing.assert_allclose(u, rhs, rtol=1.e-9, atol=0.)
    with pytest.raises(RuntimeError, match='stalled'):
        solve_response(lambda x: -x, rhs, np.ones((2, 1)), 1.e-9, 3, (), stage='cphf', timings={})


def test_v10_real_z_stalled_correction_charges_backtrack():
    # A finite-difference action need not be additive. The local slope
    # at the root is twice the slope on small correction vectors.
    def action(x):
        return x + np.maximum(x - 1., 0.)

    rhs = np.array([[[1.02]]])
    de = np.ones((1, 1))
    with pytest.raises(RuntimeError, match='stalled'):
        solve_response(action, rhs, de, 1.e-11, 2, (), stage='zvec_real', timings={})
    u, count = solve_response(action, rhs, de, 1.e-11, 3, (), stage='zvec_real', timings={})
    assert count == 3
    np.testing.assert_allclose(action(u), rhs, atol=1.e-12, rtol=0.)


def test_v10_unsupported_requests(monkeypatch):
    mol = gto.M(atom='H 0 0 0; F 0 0 .917', basis='6-31g', verbose=0)
    for key, value in (('fxc_mode', 'iso_pgg'), ('use_thc', True), ('lr_compress', 1e-5),
                       ('exchange_residual_tol', 0.), ('embedding', object()), ('unrestricted', True)):
        with pytest.raises(ValueError, match=key):
            TenXCV7.v10(mol, **{key: value})
    tx = TenXCV7.v10(mol)
    tx.srx_fit_mode = 'dense'
    with pytest.raises(ValueError, match='srx_fit_mode'):
        tx.run_scf_only()
    monkeypatch.setenv('LOUPDFT_GTO_GPUS', '0,1')
    with pytest.raises(NotImplementedError, match='single GPU'):
        TenXCV7.v10(mol)


def test_v10_final_iteration_and_zero_axis():
    # The last allowed step can be sufficient, but a large residual must fail.
    a = np.array([[2., .3], [.3, 5.]])
    rhs = np.array([[[0.], [0.]], [[8.], [-3.]]])
    opts = dict(fits=(), stage='cphf', timings={})
    with pytest.raises(RuntimeError, match='exhausted'):
        solve_response(lambda u: a @ u, rhs, np.ones((2, 1)), 1.e-9, 1, **opts)
    u, _ = solve_response(lambda u: a @ u, rhs, np.ones((2, 1)), 1.e-9, 2, **opts)
    np.testing.assert_allclose(a @ u, rhs, rtol=0., atol=1.e-12)


def test_v10_remote_molecule_and_probes(monkeypatch):
    from loupdft.tenxc_v9_magnetic import MagneticProbes

    monkeypatch.setenv('LOUPDFT_GIAO_F32', '0')
    base = gto.M(atom='O 0 0 .11; H 0 .76 -.47; H 0 -.76 -.47', basis='6-31g', verbose=0)
    xyz = base.atom_coords()
    extra = xyz[1] + [.6, .2, .4]
    results = []
    for dr in (np.zeros(3), np.array([100., -37., 53.])):
        mol = base.set_geom_(xyz + dr, unit='Bohr', inplace=False)
        probes = MagneticProbes(np.vstack((xyz + dr, extra + dr)), [0., 0., 0., .9])
        with mol.with_common_orig([5., -7., 4.]), mol.with_rinv_origin([-1., 4., 13.]):
            original, sites = mol._env.copy(), probes.centres.copy()
            with TenXCV7.v10(mol, auxbasis='def2-universal-jkfit', conv_tol=1.e-10, conv_tol_grad=1.e-7) as tx:
                nuclear = tx.giao_shielding()
                sigma, parts = tx.giao_shielding(probes=probes, return_parts=True)
                np.testing.assert_allclose(sigma[:3], nuclear, atol=1.e-7, rtol=0.)
                np.testing.assert_allclose(parts['dia'] + parts['para'], sigma, atol=1.e-9, rtol=0.)
                np.testing.assert_allclose(parts['giao_origin_bohr'], (xyz + dr).mean(axis=0), atol=1.e-12, rtol=0.)
                assert tx.mol is mol
                surface = tx.grids
                assert surface.mol is mol
                np.testing.assert_allclose(surface.coords, tx._scf_grids.coords + parts['giao_origin_bohr'],
                                           atol=1.e-12, rtol=0.)
                with pytest.raises(TypeError, match='MagneticProbes'):
                    tx.giao_shielding(probes=xyz)
                with mol.with_rinv_zeta(.9):
                    explicit = tx.giao_shielding(probes=MagneticProbes.nuclei(mol))
                    gaussian = tx.giao_shielding()
                    np.testing.assert_allclose(gaussian, explicit, atol=1.e-7, rtol=0.)
                    assert np.max(abs(gaussian - nuclear)) > 1.e-3
                results.append(sigma)
            np.testing.assert_array_equal(mol._env, original)
            np.testing.assert_array_equal(probes.centres, sites)
    np.testing.assert_allclose(*results, atol=1.e-5, rtol=0.)


def test_v10_rebuild_private_basis(monkeypatch):
    monkeypatch.setenv('LOUPDFT_V7_OVERLAP_GRIDS', '0')
    mol = gto.M(atom='H 0 0 0; F 0 0 .917', basis='6-31g', verbose=0)
    with TenXCV7.v10(mol, auxbasis='def2-universal-jkfit') as tx:
        tx.run_scf_only()
        mol.set_geom_('H 0 0 0; F 0 0 .981')
        with pytest.raises(RuntimeError, match='rebuild'):
            tx.giao_shielding()
        tx.build()
        with pytest.raises(RuntimeError, match='Run'):
            tx.make_rdm1()
        tx.run_scf_only()
        assert tx.result.converged
        np.testing.assert_allclose(tx._integral_mol.atom_coords() + tx._giao_origin, mol.atom_coords(),
                                   atol=1.e-12, rtol=0.)
        np.testing.assert_allclose(tx.h, mol.intor('int1e_kin') + mol.intor('int1e_nuc'), atol=1.e-10, rtol=0.)


def test_v10_reuse_after_failed_scf_and_grid_change():
    mol = gto.M(atom='H 0 0 0; F 0 0 .917', basis='6-31g', verbose=0)
    opts = dict(auxbasis='def2-universal-jkfit', grid_level=1, dyson_grid_level=1)
    with TenXCV7.v10(mol, **opts) as tx:
        e_scf = tx.run_scf_only()
        grid = tx.grids
        original = grid.weights.copy()
        grid.weights[:] = 0.
        np.testing.assert_array_equal(tx.grids.weights, original)
        with pytest.raises(RuntimeError, match='exhausted'):
            tx.giao_shielding(max_cycle=1)
        assert tx.e_tot == tx.result.e_tot == e_scf
        with pytest.raises(ValueError, match='dm0'):
            tx.run_scf_only(dm0=np.zeros((1, 1)))
        with pytest.raises(RuntimeError, match='Run'):
            tx.make_rdm1()
        tx.grid_level = 2
        with pytest.raises(RuntimeError, match='rebuild'):
            tx.kernel()
        tx.mol = gto.M(atom='H 0 0 1; H 0 0 1.74', basis='6-31g', verbose=0)
        tx.build()
        rebuilt = tx.kernel()
        assert rebuilt.converged
        density = tx.make_rdm1()
        with pytest.raises(NotImplementedError, match='two-scale'):
            tx.nuc_grad()
    with TenXCV7.v10(tx.mol, **(opts | dict(grid_level=2))) as fresh:
        reference = fresh.kernel()
        assert reference.converged
        np.testing.assert_allclose(rebuilt.e_tot, reference.e_tot, atol=1.e-10, rtol=0.)
        np.testing.assert_allclose(density, fresh.make_rdm1(), atol=1.e-9, rtol=0.)


def test_v10_common_energy_response_and_early_owner_close():
    mol = gto.M(atom='O 0 0 .11; H 0 .76 -.47; H 0 -.76 -.47', basis='6-31g', verbose=0)
    with TenXCV7.v10(mol, auxbasis='def2-universal-jkfit', conv_tol=1.e-11, conv_tol_grad=1.e-8) as tx:
        state = tx.kernel()
        assert state.converged
        j, x = tx.fit_j, tx.fit_x
        assert j.sparse_bytes > 0 and x.sparse_bytes == 0
        co = state.mo_coeff[:, :mol.nelectron // 2]
        # Independent J-basis contraction: M=(a-delta)I+W[(1-a)Vx+delta Vf]W.T.
        w = j._wfit
        with tx.auxmol_j.with_range_coulomb(tx.omega_x):
            v = (1.-tx.a_sr)*tx.auxmol_j.intor('int2c2e')
        with tx.auxmol_j.with_range_coulomb(tx.omega_f):
            v += tx.delta_srx*tx.auxmol_j.intor('int2c2e')
        m = w @ v @ w.T + (tx.a_sr-tx.delta_srx)*np.eye(j.naux)
        bc = j.mo_tensor(np.eye(mol.nao), co)
        expected = np.einsum('uip,pq,viq->uv', bc, m, bc, optimize=True)
        np.testing.assert_allclose(x.get_k_factors(co), expected, atol=1.e-8, rtol=0.)
        with pytest.raises(LoupDFTError, match='K-only'):
            x.get_j(co @ co.T)
        for kw in (dict(current_mgga=True), dict(use_thc=True), dict(include_quad_deriv=False)):
            with pytest.raises(NotImplementedError, match='native RI'):
                tx.giao_shielding(**kw)
        energies = [state.e_c_dyson, state.e_c_mr_os]
        sigma, parts = tx.giao_shielding(return_parts=True)
        assert np.isfinite(sigma).all() and not parts['used_thc']
        np.testing.assert_allclose([parts['ec_dyson'], parts['ec_mr_os']], energies, atol=2.e-8, rtol=0.)
        for key in ('cphf', 'zvec_real', 'zvec_imag'):
            assert parts['timings'][key + '_max_abs_residual'] < 1.e-9
            assert parts['timings'][key + '_max_rel_residual'] < 1.e-9
        j.close()
        np.testing.assert_allclose(x.get_k_factors(co), expected, atol=1.e-8, rtol=0.)


def test_v10_linear_response_release_after_limit_and_uncached_retry(monkeypatch):
    # Axial field of a diatomic: zero source plus exactly degenerate pi pairs.
    # A rejected solve on the same fit must not strand the J/K lease.
    mol = gto.M(atom='N 0 0 -.549; N 0 0 .549', basis='pcSseg-2', verbose=0)
    opts = dict(auxbasis='def2-universal-jkfit', conv_tol=1.e-10, conv_tol_grad=1.e-7,
                grid_level=3, nomega=16, for_response=True)
    monkeypatch.delenv('LOUPDFT_GTO_AOCACHE_GIB', raising=False)
    monkeypatch.setenv('LOUPDFT_GTO_AOCACHE', '1')
    with TenXCV7.v10(mol, **opts) as tx:
        e_scf = tx.run_scf_only()
        with pytest.raises(RuntimeError, match='exhausted'):
            tx.giao_shielding(tol=1.e-9, max_cycle=1)
        assert e_scf == tx.e_tot
        reference, _ = tx.giao_shielding(tol=1.e-9, return_parts=True)
        ec = tx.e_tot
        for key in ('LOUPDFT_GTO_AOCACHE_GIB', 'LOUPDFT_GTO_AOCACHE'):
            with monkeypatch.context() as settings:
                settings.setenv(key, '0')
                tensor, parts = tx.giao_shielding(tol=1.e-9, return_parts=True)
                assert not parts['timings']['window_fields']
                np.testing.assert_allclose(tensor, reference, atol=1.e-4, rtol=0.)
                np.testing.assert_allclose(tx.e_tot, ec, atol=1.e-8, rtol=0.)
                for stage in ('cphf', 'zvec_real', 'zvec_imag'):
                    assert parts['timings'][stage + '_max_abs_residual'] < 1.e-9
                    assert parts['timings'][stage + '_max_rel_residual'] < 1.e-9
        replay = tx.giao_shielding(tol=1.e-9)
        np.testing.assert_allclose(replay, reference, atol=1.e-7, rtol=0.)
        np.testing.assert_allclose(replay[0], replay[1], atol=1.e-4, rtol=0.)


def test_v10_empty_grid_chunk_and_factor_update():
    # One spatial chunk has no AO support. A successful export must still
    # initialize its five responses. The second probe combines the exact
    # transition direction before, not after, the finite-difference action.
    import ctypes
    from loupdft import tenxc_v7_nmr as nmr

    mol = gto.M(atom='O 0 0 .11; H 0 .76 -.47; H 0 -.76 -.47', basis='6-31g', verbose=0)
    with TenXCV7.v10(mol, auxbasis='def2-universal-jkfit', for_response=True) as tx:
        tx.run_scf_only()
        j = tx.fit_j
        n = 4096
        coords = np.array(tx._scf_grids.coords[:2*n], copy=True)
        weights = np.array(tx._scf_grids.weights[:2*n], copy=True)
        coords[:n] = 10000.
        weights[:n] = 0.
        j.set_grid(coords, weights, block=n)
        tx._sync_v72_xc(j)
        no = mol.nelectron // 2
        co = np.asfortranarray(tx.result.mo_coeff[:, :no])
        j.fxc_set_ref(np.sqrt(2.) * co)
        api = nmr._bind_v10_nmr_api(nmr._bind_v7_nmr_api(nmr._raw_lib()))
        args = (j._h, 1. - tx.a_sr, 1., tx.omega_x, tx.omega_lo, tx.omega_hi, tx.c_mr_os)
        ptr = nmr._ptr
        dm = np.asfortranarray(co @ co.T)
        cx = np.asfortranarray(.1 * tx.result.mo_coeff[:, no:no+no])
        corr = np.asfortranarray(dm + cx @ co.T + co @ cx.T)
        right = np.asfortranarray(np.column_stack((co, cx, -cx, co)))
        buf = np.full((2*n, 5), np.nan)
        out = np.empty((7, no, mol.nao))
        exact = np.empty_like(out)
        ready = ctypes.c_int()
        suffix = (ptr(right), no, 1, 1.e-6)
        pair = api.ldft_gto_fxc_project_v10
        assert pair(*args, ptr(dm), ptr(co), no, 0, 1.e-6, ptr(out), ctypes.byref(ready), ptr(buf),
                    len(buf)-1, 1.) == 0 and not ready.value
        assert pair(*args, ptr(dm), ptr(co), no, 0, 1.e-6, ptr(out), ctypes.byref(ready), ptr(buf),
                    len(buf), 1.) == 0 and ready.value
        # The grid is spatially reordered; do not assume which slab is first.
        assert np.isfinite(buf).all()
        assert sum(not np.any(chunk) for chunk in np.split(buf, 2)) == 1
        assert pair(*args, ptr(cx), *suffix, ptr(out), ctypes.byref(ready), ptr(buf), len(buf), 1.) == 0 and ready.value
        assert api.ldft_gto_fxc_project_v8(*args, ptr(corr), *suffix, ptr(exact), ctypes.byref(ready)) == 0 and ready.value
        assert np.linalg.norm(exact) > 1.e-9
        np.testing.assert_allclose(out, exact, atol=1.e-8, rtol=1.e-7)


def test_v10_window_moments_require_current_orbitals(monkeypatch):
    # The same K view can be repopulated with different right orbitals
    # without changing coordinates or shape. A cached G_P C_o must follow
    # that change even when the new orbital space has the same density.
    import ctypes
    from loupdft import tenxc_v7_nmr as nmr

    mol = gto.M(atom='B 0 0 0; F 0 1.31 0; F 1.13 -.65 0; F -1.13 -.65 0',
                basis='pcSseg-3', verbose=0)
    monkeypatch.setenv('LOUPDFT_GIAO_F32', '0')
    monkeypatch.setenv('LOUPDFT_GTO_AOCACHE', '1')
    monkeypatch.delenv('LOUPDFT_GTO_AOCACHE_GIB', raising=False)
    with TenXCV7.v10(mol, auxbasis='def2-universal-jkfit', for_response=True) as tx:
        tx.build()
        x = tx.fit_x
        x.set_k_single(False)
        n, no = mol.nao, mol.nelectron // 2
        co = np.linalg.qr(np.random.default_rng(42).standard_normal((n, no)))[0]
        dm = 2 * co @ co.T
        dm1, co1 = np.zeros((3, n, n)), np.zeros((3, n, no))
        api = nmr._bind_v10_nmr_api(nmr._raw_lib())

        def moment(c):
            x.set_k_right(c)
            return x._k_projected(dm, dm1=dm1, co=c, co1=co1, need_j=True)

        reference = moment(co)
        flag = ctypes.c_int()
        assert api.ldft_gto_window_fields(x._h, no, ctypes.byref(flag)) == 0
        try:
            x.giao_jk(co, dm=dm, cache_right=True)
            original = moment(co)
            co *= -1.
            flipped = moment(co)
        finally:
            assert api.ldft_gto_window_fields(x._h, 0, ctypes.byref(flag)) == 0
        for expected, first, second in zip(reference, original, flipped):
            assert np.linalg.norm(expected) > 1.e-8
            np.testing.assert_allclose(first, expected, atol=1.e-8, rtol=1.e-8)
            np.testing.assert_allclose(second, -expected, atol=1.e-8, rtol=1.e-8)


def test_v10_window_source_rejects_rebuilds():
    import ctypes
    from loupdft._lib import check, lib
    from loupdft.gto import _ptr

    mol = gto.M(atom='H 0 0 0; F 0 0 .917', basis='6-31g', verbose=0)
    with TenXCV7.v10(mol, auxbasis='def2-universal-jkfit') as tx:
        tx.build()
        j, x = tx.fit_j, tx.fit_x
        co = np.eye(mol.nao, 2)
        dm = co @ co.T
        coulomb, exchange = j.get_j(dm), x.get_k_factors(co)
        replacement = np.eye(j.naux)
        api = lib()
        for build, args in [(api.ldft_gto_build_df, (_ptr(replacement),)),
                            (api.ldft_gto_build_df_compressed, (_ptr(replacement), j.naux - 1)),
                            (api.ldft_gto_build_cholesky, (None, ctypes.c_double(1.e-9), ctypes.byref(ctypes.c_int())))]:
            with pytest.raises(LoupDFTError, match='immutable window'):
                check(build(j._h, *args))
            np.testing.assert_array_equal(j.get_j(dm), coulomb)
            np.testing.assert_array_equal(x.get_k_factors(co), exchange)
        x.close()
        with pytest.raises(LoupDFTError, match='immutable window'):
            check(api.ldft_gto_build_df(j._h, _ptr(replacement)))
        np.testing.assert_array_equal(j.get_j(dm), coulomb)


def test_v10_failed_window_view_rolls_back():
    import ctypes
    from contextlib import contextmanager
    from loupdft._lib import check, lib
    from loupdft.gto import _angular_blocks, _ptr, shells_from_mol

    api = lib()

    def basis(mol):
        si, sd, exps, coefs = shells_from_mol(mol)
        return (len(si), _ptr(si, 'i'), _ptr(sd), _ptr(exps), _ptr(coefs),
                _ptr(_angular_blocks(int(si[:, 0].max()))), mol.nao)

    @contextmanager
    def fresh(j, capacity):
        x = ctypes.c_void_p()
        zero = ctypes.c_double(0.)
        check(api.ldft_gto_create_blocks(*basis(j.mol), *basis(j.auxmol), b'',
                                         ctypes.c_double(capacity / 2**30), zero, 0, zero, zero, zero,
                                         ctypes.byref(x)))
        try:
            yield x
        finally:
            api.ldft_gto_free(x)

    def usage(x):
        used = ctypes.c_ulonglong()
        check(api.ldft_gto_arena_stats(x, ctypes.byref(used), None, None))
        return used.value

    mol = gto.M(atom='H 0 0 0; F 0 0 .917', basis='6-31g', verbose=0)
    with TenXCV7.v10(mol, auxbasis='def2-universal-jkfit') as tx:
        tx.build()
        j = tx.fit_j
        with fresh(j, 64 << 20) as probe:
            initial = usage(probe)
        # Room for the weights plus alignment, not the quadratic map.
        with fresh(j, initial + j._window_scale.nbytes + 256) as x:
            for _ in range(2):
                with pytest.raises(LoupDFTError, match='device arena exhausted'):
                    check(api.ldft_gto_window_view(x, j._h, _ptr(j._window_scale)))
                assert usage(x) == initial
                columns = ctypes.c_int()
                check(api.ldft_gto_b_device_cols(x, ctypes.byref(columns)))
                assert columns.value == 0


def test_v10_window_view_close_drops_only_its_lease(monkeypatch):
    import ctypes
    from loupdft import tenxc_v7_nmr as nmr
    from loupdft.gto import DensityFit

    monkeypatch.setenv('LOUPDFT_GTO_AOCACHE', '1')
    monkeypatch.delenv('LOUPDFT_GTO_AOCACHE_GIB', raising=False)
    mol = gto.M(atom='O 0 0 .11; H 0 .76 -.47; H 0 -.76 -.47', basis='6-31g', verbose=0)
    with TenXCV7.v10(mol, auxbasis='def2-universal-jkfit', for_response=True) as tx:
        tx.build()
        j, x = tx.fit_j, tx.fit_x
        api = nmr._bind_v10_nmr_api(nmr._raw_lib())

        def acquire(view):
            flag = ctypes.c_int()
            assert api.ldft_gto_window_fields(view._h, mol.nelectron // 2, ctypes.byref(flag)) == 0
            return flag.value

        first = acquire(x)
        if not first:
            pytest.skip('insufficient free device memory for London fields')
        sibling = DensityFit(j.mol, j.auxmol, fit_method='dense', _window_j=j, grid_gib=0.)
        try:
            assert acquire(sibling) == 0
            x.close()
            assert acquire(sibling) == first
        finally:
            sibling.close()


def test_v10_window_products_and_budget(monkeypatch):
    # The FP64 certifier could hide a transposed exchange leg in the
    # correction chart. Exercise both signs directly, including j < i.
    import ctypes

    from loupdft import tenxc_v7_nmr as nmr

    mol = gto.M(atom='O 0 0 .11; H 0 .76 -.47; H 0 -.72 -.48', basis='6-31g', verbose=0)
    with TenXCV7.v10(mol, auxbasis='def2-universal-jkfit', for_response=True) as tx:
        tx.run_scf_only()
        no = mol.nelectron // 2
        nv = mol.nao - no
        co = np.asfortranarray(tx.result.mo_coeff[:, :no])
        cv = np.asfortranarray(tx.result.mo_coeff[:, no:])
        j, x = tx.fit_j, tx.fit_x
        x.set_k_single(False)
        x.set_k_right(co)
        api = nmr._bind_v10_nmr_api(nmr._raw_lib())
        fp = ctypes.POINTER(ctypes.c_float)
        ready = ctypes.c_int()

        def configure(limit):
            monkeypatch.setenv('LOUPDFT_GTO_AOCACHE_GIB', limit)
            rc = api.ldft_gto_window_response(x._h, no, nv, nmr._ptr(co), nmr._ptr(cv), ctypes.byref(ready))
            assert rc == 0
            return ready.value

        monkeypatch.setenv('LOUPDFT_GTO_AOCACHE', '1')
        assert configure('0') == 0
        assert configure('1') == 1
        for real in (False, True):
            count = 1 if real else 3
            block = np.sin(np.arange(count * no * nv).reshape(count, no, nv) + .17).astype(np.float32)
            out = np.empty_like(block)
            rc = api.ldft_gto_window_product(x._h, no * nv, count, real,
                                             block.ctypes.data_as(fp), out.ctypes.data_as(fp))
            assert rc == 0
            cx = [cv @ u.T for u in block]
            k = x.get_k_right(cx, anti=not real)
            if real:
                dm = cx[0] @ co.T
                k = [k[0] + k[0].T - 2 * j.get_j(dm + dm.T)]
            expected = np.array([co.T @ v.T @ cv for v in k])
            np.testing.assert_allclose(out, expected, rtol=2.e-5, atol=2.e-5)
        monkeypatch.setenv('LOUPDFT_GTO_AOCACHE', '0')
        assert configure('1') == 0


def test_v10_fast_mode_parity_and_overrides(monkeypatch):
    xyz = [[0., 0., .11], [0., .76, -.47], [0., -.76, -.47]]
    sigma_ref, iso_ref = shielding(list('OHH'), xyz, xc='tenxc-v10', device='native', basis='pcSseg-2')
    sigma_fast, iso_fast, tx = shielding(list('OHH'), xyz, xc='tenxc-v10', device='native', basis='pcSseg-2',
                                         fast=True, return_mf=True)
    with tx:
        assert tx.converged and tx._fast and tx.grid_level == 1 and tx.nomega == 10
        assert tx.conv_tol == 1.e-6 and tx.conv_tol_grad == 1.e-4
    assert tx.fit_j is None
    assert np.abs(sigma_fast - sigma_ref)[1:].max() < 0.02
    assert np.abs(sigma_fast - sigma_ref)[0].max() < 0.4
    np.testing.assert_allclose(iso_fast, sigma_fast.trace(axis1=1, axis2=2) / 3, atol=1.e-12)

    # Explicit LOUPDFT_V7_NMR_F32=0 keeps exact FP64 correlated contractions even in fast mode.
    monkeypatch.setenv('LOUPDFT_V7_NMR_F32', '0')
    sigma_fp64, _ = shielding(list('OHH'), xyz, xc='tenxc-v10', device='native', basis='pcSseg-2', fast=True)
    assert np.abs(sigma_fast - sigma_fp64).max() < 5.e-3

    # Explicit scf_options still override fast defaults.
    _, _, tx_ov = shielding(list('OHH'), xyz, xc='tenxc-v10', device='native', basis='6-31g',
                            fast=True, scf_options={'nomega': 12}, return_mf=True)
    with tx_ov:
        assert tx_ov.nomega == 12 and tx_ov.grid_level == 1


@pytest.mark.parametrize('kwargs,match', [
    (dict(xc='pbe0'), 'tenxc-v10'),
    (dict(xc='tenxc-v10', grid_level=1), 'scf_options'),
    (dict(xc='tenxc-v10', conv_tol=1.e-8), 'scf_options'),
])
def test_v10_fast_mode_rejects_misuse(kwargs, match):
    with pytest.raises(ValueError, match=match):
        shielding(['H', 'F'], [[0., 0., 0.], [0., 0., .917]], device='native', basis='6-31g', fast=True, **kwargs)


def test_v10_fast_solve_response_checks_convergence():
    class _StubFit:
        def set_k_single(self, _flag):
            pass

    de = np.array([[1.0, 2.0], [3.0, 4.0]])
    rhs = np.array([[[1.0, 0.5], [-0.25, 0.75]]])

    def coupled(u):
        out = de[None] * u
        out[:, 0, 0] += 0.4 * u[:, 1, 1]
        out[:, 1, 1] += 0.4 * u[:, 0, 0]
        return out

    # Must NOT silently accept an unconverged inner iterate at max_cycle=1.
    with pytest.raises(RuntimeError, match='exhausted|stalled'):
        solve_response(coupled, rhs, de, 1e-5, 1, [_StubFit()], stage='zvec_real',
                       timings={}, inner_apply=coupled, floor=1e-5, verify=False)

    # Breakdown (non-SPD inner operator, pap <= 0) must fall through to certified FP64 loop.
    t_fb = {}
    u_fb, _ = solve_response(coupled, rhs, de, 1e-5, 20, [_StubFit()], stage='zvec_real',
                             timings=t_fb, inner_apply=lambda u: -coupled(u), floor=1e-5, verify=False)
    assert t_fb['zvec_real_fp64_checks'] >= 1
    assert np.linalg.norm(rhs - coupled(u_fb)) < 1e-5

    # Converged inner solve is accepted directly with zero FP64 checks and recorded residuals.
    t_ok = {}
    u_ok, _ = solve_response(coupled, rhs, de, 1e-4, 20, [_StubFit()], stage='zvec_real',
                             timings=t_ok, inner_apply=coupled, floor=1e-5, verify=False)
    assert t_ok['zvec_real_fp64_checks'] == 0
    assert t_ok['zvec_real_max_rel_residual'] <= 1e-4
    assert np.linalg.norm(rhs - coupled(u_ok)) <= 1e-4 * np.linalg.norm(rhs)
