"""Real wavefunctions when the only k-point is Gamma: half the plane-wave coefficients, two wavefunctions per
transform, real block algebra. The operators against the complex path on the same real functions, and whole
calculations with and without (real_gamma = 1 / 0)."""

import numpy as np
import pytest

from loupdft.system import System

import util

TIGHT = dict(scf_etol=1e-11, scf_rtol=1e-9, scf_max_iter=150)


def real_waves(s, nb, rng, nspin):
    """Random full-sphere coefficients [nspin, nb, npw_pad] of real functions: c(-G) = conj(c(G))."""
    npw = s.npw(0)
    miller = s.array("sphere_miller", np.int32, (npw, 3), index=0)
    where = {tuple(m): i for i, m in enumerate(miller)}
    minus = np.array([where[tuple(-m)] for m in miller])
    q2 = s.array("sphere_q2", np.float64, (npw,), index=0)
    x = np.zeros((nspin, nb, s.npw_pad), dtype=np.complex128)
    c = (rng.standard_normal((nspin, nb, npw)) + 1j * rng.standard_normal((nspin, nb, npw))) / (1.0 + q2)
    x[:, :, :npw] = c + c[:, :, minus].conj()
    assert np.abs(x[:, :, :npw] - x[:, :, minus].conj()).max() == 0.0
    return x


def cat(*arrays):
    return np.concatenate([np.ascontiguousarray(a).ravel().view(np.uint8) for a in arrays])


@pytest.mark.parametrize("nspin,batch,prune", [(1, 3, 1), (2, 3, 1), (1, 64, 1), (1, 3, 0), (2, 64, 0)])
def test_the_hamiltonian_on_the_half_sphere_equals_the_complex_one(nspin, batch, prune):
    # prune: the transforms skip the x slabs outside the wavefunction sphere (the default) or are full ones
    st = util.triclinic_sio()
    with System(ecut=7.0, nspin=nspin, fft_batch=batch, nbands=12, fft_prune=prune, **st) as s:
        assert s.get_i("real_gamma") == 1 and s.get_i("fft_prune") == prune
        rng = np.random.default_rng(71)
        nb = 7  # odd: the last wavefunction of a chunk stands alone in its transform
        x = real_waves(s, nb, rng, nspin)
        veff = rng.standard_normal((nspin, s.nfft))
        zero = np.zeros((nspin, s.nfft))
        ref = s.op("apply_h", cat(veff, x), np.complex128, x.shape)
        got = s.op("apply_h_gamma", cat(veff, zero, x), np.complex128, x.shape)
        scale = np.abs(ref).max()
        assert np.abs(got - ref).max() < 1e-12 * scale
        # the result is again a real function, and the padding stays empty
        assert np.all(got[:, :, s.npw(0):] == 0)
        got32 = s.op("apply_h_gamma32", cat(veff, zero, x), np.complex128, x.shape)
        assert np.abs(got32 - ref).max() < 2e-5 * scale
        # with the meta-GGA term (paired form): the local part with v_tau plus the projectors
        vtau = rng.standard_normal((nspin, s.nfft))
        nonlocal_part = ref - s.op("apply_h_local", cat(veff, x), np.complex128, x.shape)
        ref_tau = s.op("apply_h_tau", cat(veff, vtau, x), np.complex128, x.shape) + nonlocal_part
        got_tau = s.op("apply_h_gamma", cat(veff, vtau, x), np.complex128, x.shape)
        assert np.abs(got_tau - ref_tau).max() < 1e-12 * np.abs(ref_tau).max()
        got_tau32 = s.op("apply_h_gamma32", cat(veff, vtau, x), np.complex128, x.shape)
        assert np.abs(got_tau32 - ref_tau).max() < 2e-5 * np.abs(ref_tau).max()


@pytest.mark.parametrize("nspin,batch,prune", [(1, 2, 1), (2, 5, 1), (1, 2, 0)])
def test_the_density_of_real_wavefunctions_equals_the_complex_one(nspin, batch, prune):
    st = util.triclinic_sio()
    with System(ecut=7.0, nspin=nspin, fft_batch=batch, nbands=12, fft_prune=prune, **st) as s:
        assert s.get_i("fft_prune") == prune
        rng = np.random.default_rng(73)
        nb = 5
        x = real_waves(s, nb, rng, nspin)
        w = rng.uniform(0.0, 2.0 / nspin, (nspin, nb))
        ref = s.op("density_tau", cat(w, x), np.float64, (2, nspin, s.nfft))
        got = s.op("density_gamma", cat(w, x), np.float64, (3, nspin, s.nfft))
        for k in range(2):
            assert np.abs(got[k] - ref[k]).max() < 1e-12 * np.abs(ref[k]).max()
        # two wavefunctions per transform (no tau) give the same density
        assert np.abs(got[2] - ref[0]).max() < 1e-12 * np.abs(ref[0]).max()


def default_fft(ecut, st, cache={}):
    if ecut not in cache:
        with System(ecut=ecut, nbands=12, **st) as s:
            cache[ecut] = tuple(s.get_i(k) for k in ("fft1", "fft2", "fft3"))
    return cache[ecut]


@pytest.mark.parametrize("n1", [16, 18, 20, 24, 25, 27, 30, 32, 36, 40, 45, 48, 50, 54, 60, 64, 72, 75, 80, 81, 90,
                                96, 100, 108])
def test_the_fused_x_transform_equals_the_library_one(n1):
    # every generated line length, in both precisions, for two wavefunctions per transform and for the
    # meta-GGA pair; against the pruned library transforms of the same grid
    st = util.triclinic_sio()
    ecut = next(e for e in (7.0, 4.0, 2.5, 1.5) if default_fft(e, st)[0] <= n1)
    dims = dict(fft1=n1, fft2=default_fft(ecut, st)[1], fft3=default_fft(ecut, st)[2])
    # (fft_fused, fft_coop): one thread per line, lines split across lanes (even lengths >= 40), the library
    out = {}
    coop = 2 if n1 % 2 == 0 and n1 >= 40 else 0
    for fused, cp in {(2, 0), (2, coop), (0, 0)}:
        with System(ecut=ecut, nspin=2, fft_batch=3, nbands=12, fft_fused=fused, fft_coop=cp, **dims, **st) as s:
            assert s.get_i("fft1") == n1 and s.get_i("fft_prune") == 1 and s.get_i("fft_fused") == fused
            assert s.get_i("fft_coop") == (cp if fused else 0)
            rng = np.random.default_rng(83)
            x = real_waves(s, 7, rng, 2)
            veff = rng.standard_normal((2, s.nfft))
            vtau = rng.standard_normal((2, s.nfft))
            zero = np.zeros((2, s.nfft))
            out[fused, cp] = [s.op(op, cat(veff, v, x), np.complex128, x.shape)
                              for op in ("apply_h_gamma", "apply_h_gamma32") for v in (zero, vtau)]
    for key in {(2, 0), (2, coop)}:
        for k, (got, ref) in enumerate(zip(out[key], out[0, 0])):
            scale = np.abs(ref).max()
            assert np.abs(got - ref).max() < (1e-12 if k < 2 else 2e-5) * scale, (n1, key, k)
            assert np.all(got[:, :, -1] == 0)  # the padding stays empty


def test_the_cooperative_fft_on_the_108_cubed_grid(monkeypatch):
    # Only the cubic grid exercises the fused FP32 y-z plane kernel as well as fused x.
    monkeypatch.setenv("LDFT_FFT108_COOP", "3")
    st = util.triclinic_sio()
    dims = dict(fft1=108, fft2=108, fft3=108)
    out = {}
    for fused in (2, 0):
        with System(ecut=7.0, nspin=2, fft_batch=3, nbands=12, fft_fused=fused, **dims, **st) as s:
            assert s.get_i("dual_grid") == 0
            assert s.fft_dims == (108, 108, 108)
            assert s.get_i("fft_prune") == 1 and s.get_i("fft_fused") == fused
            rng = np.random.default_rng(83)
            x = real_waves(s, 7, rng, 2)
            veff = rng.standard_normal((2, s.nfft))
            vtau = rng.standard_normal((2, s.nfft))
            zero = np.zeros((2, s.nfft))
            out[fused] = [s.op(op, cat(veff, v, x), np.complex128, x.shape)
                          for op in ("apply_h_gamma", "apply_h_gamma32") for v in (zero, vtau)]
    for k, (got, ref) in enumerate(zip(out[2], out[0])):
        scale = np.abs(ref).max()
        assert np.abs(got - ref).max() < (1e-12 if k < 2 else 2e-5) * scale, (dims, k)
        assert np.all(got[:, :, -1] == 0)


@pytest.mark.parametrize("n1", [16, 18, 20, 24, 25, 27, 30, 32, 36, 40, 45, 48, 50, 54, 60, 64, 72, 75, 80, 81, 90,
                                96, 100, 108])
def test_the_fused_density_of_real_wavefunctions_equals_the_library_one(n1):
    # the y-z transforms of the occupied slabs and the x transforms adding the weighted squares into partial
    # densities, two wavefunctions to a grid (rho) or one with its T psi (rho and tau), in both precisions
    st = util.triclinic_sio()
    ecut = next(e for e in (7.0, 4.0, 2.5, 1.5) if default_fft(e, st)[0] <= n1)
    dims = dict(fft1=n1, fft2=default_fft(ecut, st)[1], fft3=default_fft(ecut, st)[2])
    out = {}
    coop = 2 if n1 % 2 == 0 and n1 >= 40 else 0
    for fused, cp in {(2, 0), (2, coop), (0, 0)}:
        with System(ecut=ecut, nspin=2, fft_batch=3, nbands=12, fft_fused=fused, fft_coop=cp, **dims, **st) as s:
            assert s.get_i("fft1") == n1 and s.get_i("fft_prune") == 1 and s.get_i("fft_fused") == fused
            rng = np.random.default_rng(79)
            x = real_waves(s, 9, rng, 2)  # odd: the last wavefunction of a chunk stands alone in its grid
            w = rng.uniform(0.0, 1.0, (2, 9))
            w[0, 2:4] = 0.0  # a grid whose pair has no weight
            w[0, 5] = 0.0  # a pair with one weight
            w[1, 1] = -0.01  # (cold smearing has negative occupations)
            inp = cat(w, x)
            got = [s.op(op, inp, np.float64, (3, 2, s.nfft)) for op in ("density_gamma", "density_gamma32")]
            # no atomics: the same sums bit for bit
            assert np.array_equal(got[0], s.op("density_gamma", inp, np.float64, (3, 2, s.nfft)))
            out[fused, cp] = got
    for key in {(2, 0), (2, coop)}:
        for k, (got, ref) in enumerate(zip(out[key], out[0, 0])):
            for part in range(3):
                scale = np.abs(ref[part]).max()
                assert np.abs(got[part] - ref[part]).max() < (1e-13 if k == 0 else 1e-5) * scale, (n1, key, k, part)


def test_the_fused_transform_is_the_default_where_the_transforms_are_pruned():
    st = util.triclinic_sio()
    d = default_fft(7.0, st)
    dims = dict(fft1=max(36, d[0]), fft2=d[1], fft3=d[2])
    with System(ecut=7.0, nbands=12, **dims, **st) as s:
        assert s.get_i("fft_fused") == 2
    with System(ecut=7.0, nbands=12, fft_fused=1, **dims, **st) as s:
        assert s.get_i("fft_fused") == 1
    with System(ecut=7.0, nbands=12, fft_prune=0, **dims, **st) as s:
        assert s.get_i("fft_fused") == 0


@pytest.mark.parametrize("method", [1, 2])
def test_the_tail_solver_reaches_the_same_state_with_a_single_matrix_eigensolver(method):
    # the projected eigenproblem by divide and conquer (1) or only its lowest pairs (2)
    st = util.triclinic_sio()
    out = {}
    for m in (0, method):
        with System(ecut=12.0, xc="pbe", nbands=12, tail_eig=m, **st) as s:
            r = s.scf(**TIGHT)
            assert r["converged"]
            out[m] = (r, s.forces_and_stress())
    (r, f), (r0, f0) = out[method], out[0]
    assert abs(r["energy"] - r0["energy"]) < 2e-9
    assert np.abs(f["forces"] - f0["forces"]).max() < 2e-7 and np.abs(f["stress"] - f0["stress"]).max() < 2e-8
    assert abs(r["iterations"] - r0["iterations"]) <= 3


@pytest.mark.parametrize("case", ["sio", "si8_ideal", "si8_r2scan"])
def test_the_tail_update_by_blocks_and_a_single_precision_rest_reaches_the_same_state(case):
    # tail_rot: X c with c split into diagonal blocks (double) and a small rest (single); the ideal Si8 cell
    # has degenerate levels, whose rotations go into the blocks
    a = 10.2
    base = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    si8 = dict(cell=a * np.eye(3), species=[util.upf("Si")], atom_species=[0] * 8, frac=np.concatenate([base, base + 0.25]))
    st, build = {"sio": (util.triclinic_sio(), dict(xc="pbe", nbands=12)),
                 "si8_ideal": (si8, dict(xc="pbe")), "si8_r2scan": (si8, dict(xc="r2scan"))}[case]
    out = {}
    for rot in (0, 1):
        with System(ecut=12.0, tail_rot=rot, tail_gram=1, **build, **st) as s:
            r = s.scf(**TIGHT)
            assert r["converged"]
            out[rot] = (r, s.forces_and_stress())
    (r, f), (r0, f0) = out[1], out[0]
    assert abs(r["energy"] - r0["energy"]) < 2e-9
    assert np.abs(f["forces"] - f0["forces"]).max() < 2e-7 and np.abs(f["stress"] - f0["stress"]).max() < 2e-8
    assert abs(r["iterations"] - r0["iterations"]) <= 2


@pytest.mark.parametrize("case", ["sio", "si8_ideal", "si8_r2scan", "si8_kpoints"])
def test_the_tail_gram_matrix_from_single_precision_terms_reaches_the_same_state(case):
    # tail_gram=2: after a solve's first update the new block's Gram matrix from c, X_s^H T and T^H T in
    # single precision; with tail_rot=2 as well neither the update nor the Rayleigh-Ritz rotation after H X has
    # a tall double-precision product left
    a = 10.2
    base = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    si8 = dict(cell=a * np.eye(3), species=[util.upf("Si")], atom_species=[0] * 8, frac=np.concatenate([base, base + 0.25]))
    si8d = dict(si8, frac=si8["frac"] + np.random.default_rng(5).normal(0.0, 0.004, (8, 3)))
    st, build = {"sio": (util.triclinic_sio(), dict(xc="pbe", nbands=12)),
                 "si8_ideal": (si8, dict(xc="pbe")), "si8_r2scan": (si8, dict(xc="r2scan")),
                 "si8_kpoints": (si8d, dict(xc="pbe", kmesh=(2, 2, 2)))}[case]
    out = {}
    # (tail_ortho: the block handed over by the single-precision phase orthonormalised by a single-precision
    # correction)
    variants = {"ref": dict(tail_gram=1, tail_rot=0, tail_ortho=0), "ortho": dict(tail_gram=1, tail_rot=0, tail_ortho=1),
                "gram": dict(tail_gram=2, tail_rot=0, tail_ortho=0), "all": dict(tail_gram=2, tail_rot=2, tail_ortho=1)}
    for name, kw in variants.items():
        with System(ecut=12.0, **kw, **build, **st) as s:
            r = s.scf(**TIGHT)
            assert r["converged"]
            out[name] = (r, s.forces_and_stress())
    r0, f0 = out["ref"]
    for name in ("ortho", "gram", "all"):
        r, f = out[name]
        assert abs(r["energy"] - r0["energy"]) < 2e-9, name
        assert np.abs(f["forces"] - f0["forces"]).max() < 2e-7, name
        assert np.abs(f["stress"] - f0["stress"]).max() < 2e-8, name
        assert abs(r["iterations"] - r0["iterations"]) <= 2, name


def gamma_cases():
    box = 12.0
    o2 = dict(cell=box * np.eye(3), species=[util.upf("O")], atom_species=[0, 0],
              frac=(np.array([[0, 0, -1.14], [0, 0, 1.14]]) + box / 2) / box)
    li2 = dict(cell=6.5 * np.eye(3), species=[util.upf("Li")], atom_species=[0, 0],
               frac=np.array([[0.0, 0.0, 0.0], [0.52, 0.49, 0.5]]))
    return {
        "sio_pbe": (util.triclinic_sio(), dict(ecut=12.0, xc="pbe", nbands=12), {}),
        "sio_pbe_double": (util.triclinic_sio(), dict(ecut=12.0, xc="pbe", nbands=12, precision="double"), {}),
        "lif_pbe_core": (util.lif(displace=0.03), dict(ecut=18.0, xc="pbe", nbands=9), {}),
        "sio_r2scan": (util.triclinic_sio(), dict(ecut=12.0, xc="r2scan", nbands=12), {}),
        "li2_metal": (li2, dict(ecut=14.0, xc="pbe", smearing="marzari-vanderbilt"), dict(smearing_width=0.02)),
        "o2_triplet_r2scan": (o2, dict(ecut=22.0, xc="r2scan", nspin=2, smearing="gaussian", nbands=10),
                              {"smearing_width": 0.005, "start_mag:0": 0.5}),
    }


@pytest.mark.parametrize("name", ["sio_pbe", "sio_pbe_double", "lif_pbe_core", "sio_r2scan", "li2_metal",
                                  "o2_triplet_r2scan"])
def test_a_calculation_with_real_wavefunctions_equals_the_complex_one(name):
    st, build, run = gamma_cases()[name]
    out = {}
    for mode in (1, 0):
        with System(real_gamma=mode, **build, **st) as s:
            assert s.get_i("real_gamma") == mode
            r = s.scf(**TIGHT, **run)
            assert r["converged"], mode
            out[mode] = (r, s.forces_and_stress())
    (r1, f1), (r0, f0) = out[1], out[0]
    assert abs(r1["energy"] - r0["energy"]) < 2e-9
    assert np.abs(f1["forces"] - f0["forces"]).max() < 2e-7
    assert np.abs(f1["stress"] - f0["stress"]).max() < 2e-8
    assert np.abs(r1["eigenvalues"][:, :4] - r0["eigenvalues"][:, :4]).max() < 1e-7
    assert abs(r1["magnetization"] - r0["magnetization"]) < 1e-6
    # (step counts differ with the rounding: 18 against 23 for the O2 case on another GPU)
    assert abs(r1["iterations"] - r0["iterations"]) <= 10


def test_real_wavefunctions_restart_after_a_move_and_are_refused_off_gamma():
    st = util.triclinic_sio()
    build = dict(ecut=12.0, xc="pbe", nbands=12)
    rng = np.random.default_rng(79)
    moved = st["frac"] + rng.uniform(-0.01, 0.01, st["frac"].shape)
    with System(**build, **st) as s:
        assert s.get_i("real_gamma") == 1
        s.scf(**TIGHT)
        s.set_positions(moved)
        r = s.scf(**TIGHT)
        assert r["converged"] and r["restarted"]
        f = s.forces_and_stress()
    with System(real_gamma=0, **build, **{**st, "frac": moved}) as s:
        rc = s.scf(**TIGHT)
        fc = s.forces_and_stress()
    assert abs(r["energy"] - rc["energy"]) < 2e-9
    assert np.abs(f["forces"] - fc["forces"]).max() < 2e-7
    assert np.abs(f["stress"] - fc["stress"]).max() < 2e-8
    # other k-points, other solvers and Hubbard shells use complex wavefunctions; asking for real ones fails
    with System(ecut=8.0, kmesh=(2, 2, 2), **util.silicon()) as s:
        assert s.get_i("real_gamma") == 0
    with System(ecut=8.0, eigensolver="davidson", **util.silicon()) as s:
        assert s.get_i("real_gamma") == 0
    with pytest.raises(RuntimeError, match="real_gamma = 1 needs"):
        System(ecut=8.0, kmesh=(2, 2, 2), real_gamma=1, **util.silicon())


@pytest.mark.parametrize("name", ["silicon", "triclinic_sio", "strained_with_basis_cell"])
def test_the_half_basis_from_the_full_one_equals_the_enumerated_one(name):
    # PwBasis::HalfOf copies the density sphere and selects the plane waves from the full sphere instead of
    # enumerating both again: the same sphere, order, wave vectors and +-G positions
    if name == "silicon":
        st, extra = util.silicon(displace=0.05), {}
    elif name == "triclinic_sio":
        st, extra = util.triclinic_sio(), {}
    else:
        st = util.triclinic_sio()
        strain = np.eye(3) + np.array([[0.01, 0.004, 0.0], [0.004, -0.006, 0.002], [0.0, 0.002, 0.008]])
        extra = dict(basis_cell=st["cell"])
        st = dict(st, cell=st["cell"] @ strain)
    with System(ecut=9.0, **extra, **st) as s:
        assert s.get_i("real_gamma") == 1
        assert s.op("half_basis_check", np.zeros(1), np.float64, (1,))[0] == 1.0
