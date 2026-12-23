"""Native Gaussian integrals (PLAN.md section 14, stages 1-2) against PySCF / libcint."""

import ctypes

import numpy as np
import pytest

from loupdft._lib import lib

pyscf = pytest.importorskip("pyscf")


def _dp(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def test_rys_table_matches_reference():
    T = np.concatenate([[0.0, 1e-9, 0.3, 3.9, 4.0, 4.1], np.linspace(5, 99.9, 37), [100.0, 150.0, 1e4]])
    for n in (1, 2, 5, 9, 12):
        x, w, xr, wr = (np.zeros(len(T) * n) for _ in range(4))
        assert lib().ldft_test_rys(n, len(T), _dp(T), _dp(x), _dp(w), _dp(xr), _dp(wr)) == 0
        np.testing.assert_allclose(x, xr, rtol=1e-12, atol=0)
        np.testing.assert_allclose(w, wr, rtol=1e-12, atol=0)
        # moments: sum_r w x^k = F_k(T)
        from scipy.special import gamma, gammainc
        for i, t in enumerate(T[:8]):
            for k in range(2 * n):
                ref = 1.0 / (2 * k + 1) if t < 1e-12 else gamma(k + 0.5) * gammainc(k + 0.5, t) / (2 * t ** (k + 0.5))
                got = np.sum(w[i * n:(i + 1) * n] * x[i * n:(i + 1) * n] ** k)
                assert abs(got - ref) <= 1e-12 * ref


@pytest.mark.parametrize("basis,aux", [("cc-pvdz", "cc-pvdz-jkfit"), ("cc-pvtz", "def2-universal-jkfit"), ("cc-pvtz", "etb")])
def test_coulomb_3c_matches_libcint(basis, aux):
    from pyscf import gto

    from loupdft.gto import shells_from_mol

    mol = gto.M(atom="O 0 0 0.12; H 0 0.76 -0.47; H 0.1 -0.76 -0.47", basis=basis, verbose=0)
    if aux == "etb":
        from pyscf import df
        aux = df.aug_etb(mol)
    auxmol = gto.M(atom=mol.atom, basis=aux, verbose=0)
    si, sd, e, c = shells_from_mol(mol)
    ai, ad, ae, ac = shells_from_mol(auxmol, prim_offset=len(e))
    shell_int = np.ascontiguousarray(np.vstack([si, ai]), np.int32)
    shell_dbl = np.ascontiguousarray(np.vstack([sd, ad]))
    exps = np.concatenate([e, ae])
    coefs = np.concatenate([c, ac])
    nao, naux = mol.nao_cart(), auxmol.nao_cart()
    out = np.zeros((nao, nao, naux))
    assert lib().ldft_test_gto_3c(len(si), len(ai), shell_int.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                                  _dp(shell_dbl), len(exps), _dp(exps), _dp(coefs), _dp(out)) == 0
    pmol = mol + auxmol
    ref = pmol.intor("int3c2e_cart", shls_slice=(0, mol.nbas, 0, mol.nbas, mol.nbas, mol.nbas + auxmol.nbas))
    err = np.abs(out - ref).max()
    assert err < 1e-11 * np.abs(ref).max(), err


@pytest.mark.parametrize("basis,aux", [("cc-pvdz", "cc-pvdz-jkfit"), ("cc-pvtz", "def2-universal-jkfit")])
def test_density_fitted_jk_matches_pyscf(basis, aux):
    from pyscf import df, gto

    from loupdft.gto import DensityFit

    mol = gto.M(atom="O 0 0 0.12; H 0 0.76 -0.47; H 0.1 -0.76 -0.47", basis=basis, verbose=0)
    auxmol = df.addons.make_auxmol(mol, aux)
    fit = DensityFit(mol, auxmol)
    rng = np.random.default_rng(3)
    n = mol.nao
    a = rng.standard_normal((n, n)) * 0.1
    dsym = a @ a.T
    danti = a - a.T
    dfobj = df.DF(mol, auxbasis=aux)
    for d, hermi in ((dsym, 1), (danti, 2)):
        vj, vk = df.df_jk.get_jk(dfobj, d, hermi=0)
        j = fit.get_j(d)
        k = fit.get_k(d)
        np.testing.assert_allclose(j, vj, atol=1e-10 * np.abs(vj).max() + 1e-13)
        np.testing.assert_allclose(k, vk, atol=1e-10 * np.abs(vk).max())
    # factored: D = X Y^T
    x = rng.standard_normal((n, 5))
    y = rng.standard_normal((n, 5))
    vk = df.df_jk.get_jk(dfobj, x @ y.T, hermi=0)[1]
    np.testing.assert_allclose(fit.get_k_factors(x, y), vk, atol=1e-10 * np.abs(vk).max())


@pytest.mark.parametrize("kind,xc,xs", [("lda", "lda,pw_mod", 1.0), ("pbe", "pbe,pbe", 1.0), ("pbe", "0.75*pbe,pbe", 0.75)])
def test_grid_xc_matches_pyscf(kind, xc, xs):
    from pyscf import df, dft, gto

    from loupdft.gto import DensityFit
    from loupdft.molecular_nmr import vxc_giao

    mol = gto.M(atom="O 0 0 0.12; H 0 0.76 -0.47; H 0.1 -0.76 -0.47", basis="cc-pvtz", verbose=0)
    mf = dft.RKS(mol, xc=xc)
    mf.grids.level = 2
    mf.conv_tol = 1e-9
    mf.kernel()
    dm = mf.make_rdm1()
    fit = DensityFit(mol, df.addons.make_auxmol(mol, "cc-pvtz-jkfit"))
    fit.set_grid(mf.grids.coords, mf.grids.weights, block=3000)  # several blocks
    exc, nel, v = fit.vxc(dm, kind, x_scale=xs)
    nel_ref, exc_ref, v_ref = mf._numint.nr_rks(mol, mf.grids, xc, dm)
    assert abs(nel - nel_ref) < 1e-10
    assert abs(exc - exc_ref) < 1e-10
    np.testing.assert_allclose(v, v_ref, atol=1e-10)
    g = fit.vxc_giao(dm, kind, x_scale=xs)
    g_ref = vxc_giao(mf, dm)
    np.testing.assert_allclose(g, g_ref, atol=1e-10 * max(1.0, np.abs(g_ref).max()))


@pytest.mark.parametrize("atom,basis,aux,xc", [
    ("O 0 0 0.12; H 0 0.76 -0.47; H 0.1 -0.76 -0.47", "cc-pvtz", "cc-pvtz-jkfit", "pbe0"),
    ("O 0 0 0.12; H 0 0.76 -0.47; H 0.1 -0.76 -0.47", "cc-pvdz", "cc-pvdz-jkfit", "pbe"),
    ("H 0 0 0; I 0 0 1.61", "def2-svp", "def2-universal-jkfit", "pbe0"),
])
def test_native_rks_matches_pyscf(atom, basis, aux, xc):
    from pyscf import dft, gto

    from loupdft.gto_scf import NativeRKS

    ecp = {"I": basis} if "I" in atom else None
    mol = gto.M(atom=atom, basis=basis, ecp=ecp, unit="Angstrom", verbose=0)
    ref = dft.RKS(mol, xc=xc).density_fit(auxbasis=aux)
    ref.grids.level = 2
    ref.conv_tol = 1e-11
    ref.kernel()
    nat = NativeRKS(mol, xc=xc, auxbasis=aux, grid_level=2, conv_tol=1e-11)
    nat.kernel()
    assert nat.converged
    assert abs(nat.e_tot - ref.e_tot) < 1e-8, (nat.e_tot, ref.e_tot)
    np.testing.assert_allclose(nat.mo_energy, ref.mo_energy, atol=1e-6)


@pytest.mark.parametrize("omega,compress", [(0., 0.), (-.42, 0.), (.42, 1.e-6)])
def test_fit_invariant_to_shell_order_and_uneven_blocks(omega, compress, monkeypatch):
    """Move a heavy atom past hydrogen and cut auxiliary blocks across angular classes."""
    from pyscf import df, gto
    from loupdft.gto import DensityFit

    atoms = [("O", (0., 0., .12)), ("H", (0., .76, -.47)), ("H", (.1, -.76, -.47))]
    mol = gto.M(atom=atoms, basis="cc-pvdz", verbose=0)
    rng = np.random.default_rng(42)
    x, y = rng.normal(size=(2, mol.nao, 5)) * .2
    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")

    def evaluate(m, p):
        aux = df.addons.make_auxmol(m, "def2-universal-jkfit")
        fit = DensityFit(m, aux, omega=omega, compress=compress)
        if compress:
            assert fit.naux < aux.nao
        result = [fit.get_j(x[p] @ x[p].T), fit.get_k_factors(x[p], y[p])]
        grad = None
        if not omega:
            for field in fit.giao_jk(x[p]):
                result.extend(field)
            grad = np.zeros((m.natm, 3))
            for basis, part in zip((m, aux), fit.grad_jk(x[p], .25)):
                for atom, (_, _, start, end) in enumerate(basis.aoslice_by_atom()):
                    grad[atom] += part[start:end].sum(axis=0)
        return np.asarray(result), grad

    ref, grad_ref = evaluate(mol, np.arange(mol.nao))
    order = [1, 0, 2]
    perm = np.concatenate([np.arange(start, end) for start, end in mol.aoslice_by_atom()[order, 2:]])
    moved = gto.M(atom=[atoms[i] for i in order], basis="cc-pvdz", verbose=0)
    monkeypatch.setenv("LOUPDFT_GTO_RAW_CMAX", "19")
    got, grad = evaluate(moved, perm)
    np.testing.assert_allclose(got, ref[:, perm][:, :, perm], atol=2.e-9, rtol=1.e-9)
    if not omega:
        np.testing.assert_allclose(grad, grad_ref[order], atol=2.e-9, rtol=1.e-9)


@pytest.mark.parametrize("basis,aux", [
    ("cc-pvdz", "cc-pvdz-jkfit"),
    ("cc-pvtz", "def2-universal-jkfit"),
    # A g orbital on one centre forces the general Rys workspace.
    ({"default": "cc-pvdz", "O": "cc-pvqz"}, "def2-universal-jkfit"),
])
def test_giao_jk_matches_reference(basis, aux, monkeypatch):
    from pyscf import df, dft, gto

    from loupdft.gto import DensityFit
    from loupdft.molecular_nmr import jk_giao_df

    mol = gto.M(atom="O 0 0 0.12; H 0 0.76 -0.47; C 0.1 -0.9 -0.6", basis=basis, charge=1, verbose=0)
    auxmol = df.addons.make_auxmol(mol, aux)
    rng = np.random.default_rng(5)
    mocc = rng.standard_normal((mol.nao, 7)) * 0.2
    dm = 2.0 * mocc @ mocc.T
    vj_ref, vk_ref = jk_giao_df(mol, auxmol, dm, mocc)
    fit = DensityFit(mol, auxmol)
    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    vj, vk = fit.giao_jk(mocc)
    # the reference transforms in single precision (rounding 1e-7 of the largest element); this one is double
    np.testing.assert_allclose(vj, vj_ref, atol=1e-6 * np.abs(vj_ref).max())
    np.testing.assert_allclose(vk, vk_ref, atol=1e-6 * np.abs(vk_ref).max())
    # the default: K's contraction in FP32 (J unchanged); shieldings move by ~3e-5 ppm (caffeine)
    monkeypatch.setenv("LOUPDFT_GIAO_F32", "1")
    vj32, vk32 = fit.giao_jk(mocc)
    np.testing.assert_allclose(vj32, vj, atol=1e-12 * np.abs(vj).max())
    np.testing.assert_allclose(vk32, vk, atol=2e-5 * np.abs(vk).max())

    # Only the Cartesian dipoles are reusable. Change the density and compare
    # the warm fit with a separately contracted, split-pair calculation.
    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    changed = mocc.copy()
    changed[:, 0] *= 0.25
    j2, k2 = fit.giao_jk(changed)
    monkeypatch.setenv("LOUPDFT_GIAO_FORCE_CHUNK", "32")
    js, ks = fit.giao_jk(changed)
    np.testing.assert_allclose(j2, js, atol=2e-10, rtol=2e-10)
    np.testing.assert_allclose(k2, ks, atol=2e-10, rtol=2e-10)


def test_giao_empty_pair_list(monkeypatch):
    """The one-centre London factor is zero, even away from the origin."""
    from pyscf import df, gto
    from loupdft.gto import DensityFit

    mol = gto.M(atom="Ne 1.0 -0.5 0.1", basis="cc-pvdz", verbose=0)
    fit = DensityFit(mol, df.addons.make_auxmol(mol, "def2-universal-jkfit"))
    co = np.random.default_rng(42).normal(size=(mol.nao, 5))
    monkeypatch.setenv("LOUPDFT_GIAO_SKIP_ONE_CENTER", "1")
    j, k = fit.giao_jk(co)
    np.testing.assert_array_equal(j, 0)
    np.testing.assert_array_equal(k, 0)


@pytest.mark.parametrize("xc", ["pbe0", "pbe"])
def test_native_giao_shielding_matches_pyscf_df(xc):
    """The whole molecular NMR on the native engine against the same calculation on a PySCF DF mean field."""
    from pyscf import dft, gto

    from loupdft.gto_scf import NativeRKS
    from loupdft.molecular_nmr import giao_shielding

    mol = gto.M(atom="O 0 0 0.12; H 0 0.76 -0.47; H 0.1 -0.76 -0.47", basis="cc-pvtz", verbose=0)
    ref = dft.RKS(mol, xc=xc).density_fit(auxbasis="cc-pvtz-jkfit")
    ref.grids.level = 3
    ref.conv_tol = 1e-11
    ref.kernel()
    s_ref = giao_shielding(ref, giao_2e="df")
    nat = NativeRKS(mol, xc=xc, auxbasis="cc-pvtz-jkfit", grid_level=3, conv_tol=1e-11)
    nat.kernel()
    s_nat, parts = giao_shielding(nat, return_parts=True)
    np.testing.assert_allclose(s_nat, s_ref, atol=1e-3)
    assert (parts["timings"]["cphf_iterations"] > 0) == (xc == "pbe0")


def test_exchange_right_matches_factored():
    """K with a cached right factor (several left factors, antisymmetric option) against get_k_factors."""
    from pyscf import df, gto

    from loupdft.gto import DensityFit

    mol = gto.M(atom="O 0 0 0.12; H 0 0.76 -0.47; H 0.1 -0.76 -0.47", basis="cc-pvdz", verbose=0)
    fit = DensityFit(mol, df.make_auxmol(mol, "cc-pvdz-jkfit"))
    rng = np.random.default_rng(3)
    y = rng.standard_normal((mol.nao, 5))
    xs = [rng.standard_normal((mol.nao, 5)) for _ in range(3)]
    fit.set_k_right(y)
    k = fit.get_k_right(xs)
    ka = fit.get_k_right(xs, anti=True)
    for s, x in enumerate(xs):
        ref = fit.get_k_factors(x, y)
        np.testing.assert_allclose(k[s], ref, atol=1e-12 * np.abs(ref).max())
        np.testing.assert_allclose(ka[s], ref - ref.T, atol=1e-12 * np.abs(ref).max())


def test_shielding_device_native_matches_cpu_df():
    """shielding(device='native') (coarse-grid start, SCF gradient 1e-7) against device='cpu' with the same basis."""
    from loupdft.molecular_nmr import shielding

    syms = ["O", "H", "H"]
    pos = [[0, 0, 0.12], [0, 0.76, -0.47], [0.1, -0.76, -0.47]]
    kw = dict(xc="pbe0", basis="cc-pvtz", auxbasis="cc-pvtz-jkfit", grid_level=3)
    s_nat, iso_nat = shielding(syms, pos, device="native", **kw)
    s_cpu, iso_cpu = shielding(syms, pos, device="cpu", **kw)
    np.testing.assert_allclose(s_nat, s_cpu, atol=2e-3)


def test_native_scf_single_precision_k_start():
    """Early cycles with single-precision K (single_switch) reach the double-precision SCF energy."""
    from pyscf import gto

    from loupdft.gto_scf import NativeRKS

    mol = gto.M(atom="O 0 0 0.12; H 0 0.76 -0.47; H 0.1 -0.76 -0.47", basis="cc-pvtz", verbose=0)
    ref = NativeRKS(mol, xc="pbe0", auxbasis="cc-pvtz-jkfit", grid_level=3)
    e_ref = ref.kernel()
    mf = NativeRKS(mol, xc="pbe0", auxbasis="cc-pvtz-jkfit", grid_level=3, single_switch=1e-4)
    e = mf.kernel()
    assert mf.converged and mf.single_cycles > 0
    assert abs(e - e_ref) < 1e-9
    k64 = ref.fit.get_k_factors(ref.mo_coeff[:, :5])
    ref.fit.set_k_single(True)
    k32 = ref.fit.get_k_factors(ref.mo_coeff[:, :5])
    ref.fit.set_k_single(False)
    assert np.abs(k32 - k64).max() < 1e-5 * np.abs(k64).max()


def test_native_scf_single_precision_start_pbe():
    """The single phase with a pure functional (FP32 XC product only) reaches the double-precision energy."""
    from pyscf import gto

    from loupdft.gto_scf import NativeRKS

    mol = gto.M(atom="O 0 0 0.12; H 0 0.76 -0.47; H 0.1 -0.76 -0.47", basis="cc-pvtz", verbose=0)
    e_ref = NativeRKS(mol, xc="pbe", auxbasis="cc-pvtz-jkfit", grid_level=3).kernel()
    mf = NativeRKS(mol, xc="pbe", auxbasis="cc-pvtz-jkfit", grid_level=3, single_switch=1e-4)
    e = mf.kernel()
    assert mf.converged and mf.single_cycles > 0
    assert abs(e - e_ref) < 1e-9


def test_small_gemm_matches_padded_numpy_products():
    from contextlib import closing

    from pyscf import gto

    from loupdft._lib import check
    from loupdft.gto import DensityFit, _ptr

    mol = gto.M(atom="H 0 0 0; H 0 0 1", basis="cc-pvdz", verbose=0)
    aux = gto.M(atom=mol.atom, basis="cc-pvdz-jkfit", verbose=0)
    rng = np.random.default_rng(42)
    with closing(DensityFit(mol, aux, arena_gib=0.5)) as fit:
        for m, n, k, ta, tb in ((15, 17, 16, 0, 0), (16, 16, 16, 0, 0), (37, 49, 31, 1, 0),
                                (47, 33, 25, 0, 1), (21, 20, 19, 1, 1), (27, 35, 0, 1, 0),
                                (256, 256, 512, 0, 1), (64, 64, 513, 1, 0)):
            ar, ac = (k, m) if ta else (m, k)
            br, bc = (n, k) if tb else (k, n)
            a = np.asfortranarray(rng.standard_normal((ar + 3, ac)))
            b = np.asfortranarray(rng.standard_normal((br + 5, bc)))
            ref = -1.25 * ((a[:ar].T if ta else a[:ar]) @ (b[:br].T if tb else b[:br]))
            for mode in (3, 4):
                c = np.asfortranarray(rng.standard_normal((m + 7, n)))
                expected = c.copy()
                if mode == 4:
                    c[:m] = np.nan  # beta=0 must not read the previous output
                expected[:m] = ref + (0.5 * expected[:m] if mode == 3 else 0.)
                check(lib().ldft_gto_test_gemm(fit._h, ta, tb, m, n, k, _ptr(a), a.shape[0], _ptr(b),
                                              b.shape[0], _ptr(c), c.shape[0], mode, 0))
                np.testing.assert_allclose(c[:m], expected[:m], rtol=2e-13, atol=1e-12)
                np.testing.assert_array_equal(c[m:], expected[m:])


@pytest.mark.parametrize("ta,tb", [(0, 0), (1, 0), (0, 1), (1, 1)])
def test_ozaki_gemm_matches_dgemm(ta, tb):
    """The INT8 Ozaki product (8 slices) against DGEMM: errors ~1e-15 relative to max |A_i.| max |B_.j| k."""

    from pyscf import gto

    from loupdft._lib import check, lib
    from loupdft.gto import DensityFit, _ptr

    mol = gto.M(atom="O 0 0 0; H 0 0 1", basis="cc-pvdz", spin=1, verbose=0)
    fit = DensityFit(mol, gto.M(atom="O 0 0 0; H 0 0 1", basis="cc-pvdz-jkfit", spin=1, verbose=0), arena_gib=0.5)
    rng = np.random.default_rng(3)
    # The long dot has tails in both output axes and in the split INT8 contraction.
    for m, n, k in ((300, 200, 500), (1000, 51, 640), (64, 64, 16), (1711, 139, 133), (105, 97, 3013)):
        a = rng.standard_normal((k, m) if ta else (m, k))
        b = rng.standard_normal((n, k) if tb else (k, n))
        a *= 10.0 ** rng.uniform(-6, 3, a.shape[0])[:, None]  # rows over nine decades
        c0 = rng.standard_normal((m, n))
        af, bf = np.asfortranarray(a), np.asfortranarray(b)
        out = []
        for mode, sl in ((0, 0), (1, 8), (1, 4)):
            c = np.asfortranarray(c0.copy())
            check(lib().ldft_gto_test_gemm(fit._h, ta, tb, m, n, k, _ptr(af), af.shape[0], _ptr(bf), bf.shape[0],
                                          _ptr(c), m, mode, sl))
            out.append(c)
        opa = a.T if ta else a
        opb = b.T if tb else b
        bound = np.abs(opa).max(1)[:, None] * np.abs(opb).max(0)[None, :] * k
        assert np.all(np.abs(out[1] - out[0]) <= 1e-15 * bound + 1e-15 * np.abs(c0))
        err4 = np.abs(out[2] - out[0]) / bound
        assert err4.max() < 2.0 ** -26 and err4.max() > 1e-14  # four slices: ~28 bits, really truncated
    # gemm_f64 with a contraction longer than one INT8 product holds (chunks accumulated in C)
    m, n, k = 40, 32, 30000
    a = rng.standard_normal((k, m) if ta else (m, k))
    b = rng.standard_normal((n, k) if tb else (k, n))
    c0 = rng.standard_normal((m, n))
    af, bf = np.asfortranarray(a), np.asfortranarray(b)
    res = []
    for mode in (0, 2):
        c = np.asfortranarray(c0.copy())
        check(lib().ldft_gto_test_gemm(fit._h, ta, tb, m, n, k, _ptr(af), af.shape[0], _ptr(bf), bf.shape[0],
                                      _ptr(c), m, mode, 8))
        res.append(c)
    assert np.abs(res[1] - res[0]).max() < 1e-12 * np.sqrt(k)


@pytest.mark.parametrize("env", [
    {"LOUPDFT_GTO_HOST_WORK": "1"},
    {"LOUPDFT_GTO_HOST_WORK": "1", "LOUPDFT_GTO_HOST_B": "1"},
    {"LOUPDFT_GTO_B_DEVICE_GIB": "0", "LOUPDFT_GTO_DIRECT": "0", "LOUPDFT_GTO_HOST_WORK": "0"},
    {"LOUPDFT_GTO_DIRECT": "1", "LOUPDFT_GTO_RAW_CMAX": "20", "LOUPDFT_GTO_OCHUNK": "2"},
    {"LOUPDFT_GTO_DIRECT": "1", "LOUPDFT_GTO_HOST_WORK": "1", "LOUPDFT_GTO_OCHUNK": "3"},
], ids=["work_host", "work_host_b_host", "zero_cap", "direct", "direct_work_host"])
def test_memory_modes_match_device(env, monkeypatch):
    """Work arrays in host memory, B on the host and the direct mode (B recomputed) against everything on the GPU:
    J, K, factored K, J deferred around K, the cached right factor and the GIAO J/K."""
    from pyscf import df, gto

    from loupdft.gto import DensityFit

    mol = gto.M(atom="O 0 0 0.12; H 0 0.76 -0.47; C 0.1 -0.9 -0.6", basis="cc-pvdz", charge=1, verbose=0)
    auxmol = df.addons.make_auxmol(mol, "cc-pvdz-jkfit")
    monkeypatch.setenv("LOUPDFT_GTO_UNPACK_MB", "0.1")  # several unpack blocks
    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    rng = np.random.default_rng(7)
    n = mol.nao
    a = rng.standard_normal((n, n)) * 0.1
    d = a @ a.T
    x = rng.standard_normal((n, 7)) * 0.3
    y = rng.standard_normal((n, 7)) * 0.3
    xs = [rng.standard_normal((n, 7)) for _ in range(3)]

    def run(fit):
        out = [fit.get_j(d), fit.get_k(d), fit.get_k_factors(x, y), fit.get_k_factors(x)]
        fit.defer_j(x @ x.T)
        out.append(fit.get_k_factors(x))
        out.append(fit.take_j())
        fit.set_k_right(y)
        if not fit.direct:
            # Exercise partial P blocks, including the pinned right-factor pipeline.
            delta = 1e-4 * x
            expected = fit.get_k_factors(y + delta) - fit.get_k_factors(y)
            np.testing.assert_allclose(fit._exchange_delta(delta), expected, atol=2e-6 * np.abs(expected).max(), rtol=0)
        out += list(fit.get_k_right(xs)) + list(fit.get_k_right(xs, anti=True))
        out += list(fit.giao_jk(x))
        return out

    ref = run(DensityFit(mol, auxmol))
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    fit = DensityFit(mol, auxmol)
    assert fit.direct == (env.get("LOUPDFT_GTO_DIRECT") == "1")
    assert fit.work_host == (env.get("LOUPDFT_GTO_HOST_WORK") == "1")
    if env.get("LOUPDFT_GTO_B_DEVICE_GIB") == "0" or env.get("LOUPDFT_GTO_HOST_B") == "1":
        assert fit.b_device_cols == 0
    for r, t in zip(ref, run(fit)):
        np.testing.assert_allclose(t, r, atol=1e-11 * np.abs(r).max() + 1e-14)


def test_local_exchange_matches_full():
    """Exchange with Cholesky-localized occupied orbitals and AO domains (opt-in k_local): exact with complete
    domains, close at 1e-6, FP32 path, and the same SCF energy."""
    from pyscf import gto

    from loupdft.gto_scf import NativeRKS

    mol = gto.M(atom="O 0 0 0; H 0 0.76 0.59; H 0 -0.76 0.59; O 0 0 4.0; H 0 0.76 4.59; H 0 -0.76 4.59",
                basis="cc-pvdz", verbose=0)
    ref = NativeRKS(mol, xc="pbe0", auxbasis="cc-pvdz-jkfit", grid_level=2)
    e_ref = ref.kernel()
    co = ref.mo_coeff[:, ref.mo_occ > 0]
    k = ref.fit.get_k_factors(co)
    for group in (1, 3, 8):
        kl = ref.fit.get_k_local(co, 1e-14, group)
        np.testing.assert_allclose(kl, k, atol=1e-11 * np.abs(k).max())
    kl = ref.fit.get_k_local(co, 1e-6, 2)
    assert np.abs(kl - k).max() < 1e-4 * np.abs(k).max()
    ref.fit.set_k_single(True)
    k32 = ref.fit.get_k_local(co, 1e-14, 3)
    ref.fit.set_k_single(False)
    assert np.abs(k32 - k).max() < 1e-5 * np.abs(k).max()
    mf = NativeRKS(mol, xc="pbe0", auxbasis="cc-pvdz-jkfit", grid_level=2, k_local=1e-10)
    e = mf.kernel()
    assert mf.converged and abs(e - e_ref) < 1e-8
