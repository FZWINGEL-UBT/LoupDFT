"""Analytic nuclear gradients of the native Gaussian engine (PLAN.md section 16): central differences of the
native energy, PySCF's DF-RKS gradient with grid response, and the optimiser."""
import numpy as np
import pytest

WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0.05 -0.7572 -0.4692"
AUX = "def2-universal-jkfit"
PYXC = {"hf": "hf", "lda": "lda,pw_mod", "pbe": "pbe,pbe", "pbe0": "pbe0"}


def _native(mol, xc, dm0=None, **kw):
    from loupdft.gto_scf import NativeRKS
    mf = NativeRKS(mol, xc=xc, auxbasis=AUX, grid_level=kw.pop("grid_level", 3), conv_tol=1e-13, conv_tol_grad=1e-9,
                   max_cycle=200, **kw)
    mf.kernel(dm0=dm0)
    assert mf.converged
    return mf


def test_compressed_grad_jk_leaves_outputs_untouched(monkeypatch):
    import ctypes
    from pyscf import df, gto
    from loupdft._lib import LoupDFTError, check, lib
    from loupdft.gto import DensityFit, _ptr

    monkeypatch.setenv("LOUPDFT_GTO_DIRECT", "0")
    mol = gto.M(atom=WATER, basis="sto-3g", verbose=0)
    aux = df.addons.make_auxmol(mol, AUX)
    fit = DensityFit(mol, aux, fit_method="dense", omega=0.0, compress=0.1)
    x = np.eye(mol.nao, mol.nelectron // 2, order="F")
    assert 0 < fit.naux < aux.nao
    # Non-cached compressed GIAO JK is supported (for TenXC RSH); caching requires uncompressed DF.
    vj, vk = fit.giao_jk(x)
    assert vj.shape == (3, mol.nao, mol.nao) and np.all(np.isfinite(vj))
    assert vk.shape == (3, mol.nao, mol.nao) and np.all(np.isfinite(vk))
    with pytest.raises(LoupDFTError, match="uncompressed"):
        fit._giao_jk_raw(x, 2.0 * (x @ x.T), cache_right=True)
    ao = np.full((3, mol.nao), 123.5)
    auxiliary = np.full((3, aux.nao), -42.5)
    rc = lib().ldft_gto_grad_jk(fit._h, _ptr(x), x.shape[1], ctypes.c_double(.25), _ptr(ao), _ptr(auxiliary))
    with pytest.raises(LoupDFTError, match="uncompressed"):
        check(rc)
    assert np.all(ao == 123.5) and np.all(auxiliary == -42.5)
    with pytest.raises(LoupDFTError, match="uncompressed"):
        fit.grad_jk(x, .25)


@pytest.mark.parametrize("omega,j_scale,hyb", [
    (0.42, 1.0, 0.5),
    (0.42, 0.0, 0.5),
    (0.42, 0.0, -0.25),
    (-0.42, 1.0, 0.5),
    (-0.42, 0.0, 0.5),
])
def test_range_separated_grad_jk_matches_fd(omega, j_scale, hyb):
    """Exact <1e-7 Ha/Bohr central-FD verification of range-separated grad_jk (erf, erfc, K-only, signed hyb)."""
    from pyscf import df, gto
    from loupdft.gto import DensityFit
    from loupdft.gto_grad import _atom_of

    mol = gto.M(atom=WATER, basis="cc-pvdz", verbose=0)
    aux = df.addons.make_auxmol(mol, AUX)
    rng = np.random.default_rng(7)
    x, _ = np.linalg.qr(rng.standard_normal((mol.nao, mol.nelectron // 2)))
    dm = x @ x.T

    def energy_at(coords):
        m = mol.set_geom_(coords, unit="Bohr", inplace=False)
        a = df.addons.make_auxmol(m, AUX)
        f = DensityFit(m, a, fit_method="dense", omega=omega, lindep=1e-10)
        e = 0.0
        if j_scale != 0.0:
            e += 0.5 * j_scale * float(np.einsum("ij,ji->", dm, f.get_j(dm)))
        if hyb != 0.0:
            e -= 0.25 * hyb * float(np.einsum("ij,ji->", dm, f.get_k_factors(x)))
        return e

    fit = DensityFit(mol, aux, fit_method="dense", omega=omega, lindep=1e-10)
    ho, ha = fit.grad_jk(x, hyb, j_scale=j_scale)
    g = np.zeros((mol.natm, 3))
    np.add.at(g, _atom_of(mol), ho)
    np.add.at(g, _atom_of(aux), ha)
    assert np.abs(g.sum(axis=0)).max() < 1e-9

    h, c0 = 1e-4, mol.atom_coords()
    for ia, ax in [(0, 2), (1, 1), (2, 0)]:
        cp, cm = c0.copy(), c0.copy()
        cp[ia, ax] += h
        cm[ia, ax] -= h
        fd = (energy_at(cp) - energy_at(cm)) / (2.0 * h)
        assert abs(fd - g[ia, ax]) < 1e-7, (omega, j_scale, hyb, ia, ax, fd, g[ia, ax])


@pytest.mark.parametrize("kind,omega", [
    ("r2scan", 0.0),
    ("sr_pbe_drpa", 0.42),
    ("sr_hjs", 0.42),
    ("sr_r2scan_drpa", 0.42),
    ("sr_r2scan_ityh_drpa", 0.42),
    ("sr_r2scan_ityh", 0.42),
])
def test_mgga_and_sr_xc_grad_matches_fd(kind, omega):
    """Exact <1e-7 Ha/Bohr central-FD verification of GPU xc_grad & xc_grad_uks for mGGA and SR functionals."""
    from pyscf import df, dft, gto
    from loupdft.gto import DensityFit
    from loupdft.gto_grad import _atom_of, becke_radii_table

    mol = gto.M(atom=WATER, basis="cc-pvdz", verbose=0)
    aux = df.addons.make_auxmol(mol, AUX)
    rng = np.random.default_rng(11)
    xa = rng.standard_normal((mol.nao, 3))
    xb = rng.standard_normal((mol.nao, 2))
    x_rks = np.sqrt(2.0) * xa

    def eval_e(coords, uks=False):
        m = mol.set_geom_(coords, unit="Bohr", inplace=False)
        a = df.addons.make_auxmol(m, AUX)
        gr = dft.gen_grid.Grids(m)
        gr.level = 2
        gr.build()
        f = DensityFit(m, a, fit_method="dense")
        f.set_grid(gr.coords, gr.weights)
        if uks:
            e, _, _, _ = f.vxc_uks_rs(None, None, kind, 0.75, 0.5, factors_a=xa, factors_b=xb, omega=omega)
        else:
            e, _, _ = f.vxc(None, kind, 0.75, 0.5, factors=x_rks, omega=omega)
        return float(e)

    gr0 = dft.gen_grid.Grids(mol)
    gr0.level = 2
    gr0.build()
    fit = DensityFit(mol, aux, fit_method="dense")
    fit.set_grid(gr0.coords, gr0.weights)
    _, g_rks = fit.xc_grad(x_rks, kind, 0.75, 0.5, mol.atom_coords(), _atom_of(mol),
                           gr0.atm_idx, gr0.quadrature_weights, becke_radii_table(gr0), omega=omega)
    _, g_uks = fit.xc_grad_uks(xa, xb, kind, 0.75, 0.5, mol.atom_coords(), _atom_of(mol),
                               gr0.atm_idx, gr0.quadrature_weights, becke_radii_table(gr0), omega=omega)
    assert np.abs(g_rks.sum(axis=0)).max() < 1e-8
    assert np.abs(g_uks.sum(axis=0)).max() < 1e-8

    h, c0 = 1e-4, mol.atom_coords()
    for ia, ax in [(0, 2), (1, 1), (2, 0)]:
        cp, cm = c0.copy(), c0.copy()
        cp[ia, ax] += h
        cm[ia, ax] -= h
        fd_rks = (eval_e(cp, False) - eval_e(cm, False)) / (2.0 * h)
        fd_uks = (eval_e(cp, True) - eval_e(cm, True)) / (2.0 * h)
        assert abs(fd_rks - g_rks[ia, ax]) < 1e-7, ("RKS", kind, ia, ax, fd_rks, g_rks[ia, ax])
        assert abs(fd_uks - g_uks[ia, ax]) < 1e-7, ("UKS", kind, ia, ax, fd_uks, g_uks[ia, ax])


def test_nuc_grad_rejects_missing_hook_derivative():
    from pyscf import gto

    mol = gto.M(atom="H 0 0 0; H 0 0 .76", basis="sto-3g", verbose=0)
    # Position-dependent energy with no density derivative.
    def hook(dm, grid):
        return grid.mol.energy_nuc(), np.zeros_like(dm)

    mf = _native(mol, "pbe0", grid_level=0, neural_xc_hook=hook)
    with pytest.raises(NotImplementedError, match="neural_xc_hook"):
        mf.nuc_grad()


@pytest.mark.parametrize("xc", ["hf", "lda", "pbe", "pbe0", "r2scan", "r2scan0", "r2scan50"])
def test_gradient_matches_central_differences(xc):
    from pyscf import gto
    mol = gto.M(atom=WATER, basis="cc-pvdz", verbose=0)
    mf = _native(mol, xc)
    g = mf.nuc_grad()
    assert np.abs(g.sum(axis=0)).max() < 1e-7
    h, dm0, c0 = 1e-4, mf.make_rdm1(), mol.atom_coords()
    for ia, x in [(0, 2), (1, 1), (1, 2), (2, 0)]:
        e = []
        for s in (1, -1):
            c = c0.copy()
            c[ia, x] += s * h
            e.append(_native(mol.set_geom_(c, unit="Bohr", inplace=False), xc, dm0).e_tot)
        assert abs((e[0] - e[1]) / (2 * h) - g[ia, x]) < 1e-7, (xc, ia, x, (e[0] - e[1]) / (2 * h), g[ia, x])


@pytest.mark.parametrize("xc", ["r2scan", "r2scan0"])
def test_uks_mgga_gradient_matches_central_differences(xc):
    """Exact <1e-7 Ha/Bohr central-FD verification of NativeUKS meta-GGA nuclear gradients on OH doublet."""
    from pyscf import gto
    from loupdft.gto_scf import NativeUKS

    mol = gto.M(atom="O 0 0 0; H 0 0 0.99", basis="cc-pvdz", spin=1, verbose=0)

    def run_uks(m, dm0=None):
        mf = NativeUKS(m, xc=xc, auxbasis=AUX, grid_level=3, conv_tol=1e-13, conv_tol_grad=1e-10, max_cycle=200)
        mf.kernel(dm0=dm0)
        assert mf.converged
        return mf

    mf = run_uks(mol)
    g = mf.nuc_grad()
    assert np.abs(g.sum(axis=0)).max() < 1e-7
    h, dm0, c0 = 1e-4, mf.make_rdm1(), mol.atom_coords()
    for ia, ax in [(0, 2), (1, 2)]:
        cp, cm = c0.copy(), c0.copy()
        cp[ia, ax] += h
        cm[ia, ax] -= h
        ep = run_uks(mol.set_geom_(cp, unit="Bohr", inplace=False), dm0).e_tot
        em = run_uks(mol.set_geom_(cm, unit="Bohr", inplace=False), dm0).e_tot
        fd = (ep - em) / (2.0 * h)
        assert abs(fd - g[ia, ax]) < 1e-7, (xc, ia, ax, fd, g[ia, ax])


@pytest.mark.parametrize("xc,basis", [("pbe0", "pcseg-1"), ("pbe", "cc-pvdz"), ("hf", "cc-pvdz")])
def test_gradient_matches_pyscf_df(xc, basis):
    from pyscf import dft, gto, scf
    mol = gto.M(atom=WATER, basis=basis, verbose=0)
    g = _native(mol, xc).nuc_grad()
    ref = scf.RHF(mol).density_fit(auxbasis=AUX) if xc == "hf" else dft.RKS(mol, xc=PYXC[xc]).density_fit(auxbasis=AUX)
    if xc != "hf":
        ref.grids.level = 3
    ref.conv_tol = 1e-12
    ref.kernel()
    gr = ref.nuc_grad_method()
    if xc != "hf":
        gr.grid_response = True
    np.testing.assert_allclose(g, gr.kernel(), atol=1e-5)


def test_gradient_after_coarse_grid_and_single_phase():
    """The NMR runs' SCF options (coarse first grid, FP32 early K / XC) give the same forces."""
    from pyscf import gto
    mol = gto.M(atom=WATER, basis="cc-pvdz", verbose=0)
    g0 = _native(mol, "pbe0").nuc_grad()
    g1 = _native(mol, "pbe0", coarse_grid_level=1, coarse_switch=1e-3, single_switch=1e-5).nuc_grad()
    np.testing.assert_allclose(g1, g0, atol=2e-6)


@pytest.mark.parametrize("opts", [{"fit_method": "local"}, {"k_method": "cosx"}, {"k_local": 1e-6}])
def test_approximate_energy_cannot_get_dense_gradient(opts):
    from pyscf import gto
    from loupdft.gto_grad import nuc_grad
    from loupdft.molecular_opt import NativeCalculator

    with pytest.raises(NotImplementedError):
        NativeCalculator(**opts)
    mf = _native(gto.M(atom=WATER, basis="cc-pvdz", verbose=0), "pbe0", **opts)
    with pytest.raises(NotImplementedError, match="dense DF"):
        mf.nuc_grad()
    with pytest.raises(NotImplementedError, match="dense DF"):
        nuc_grad(mf)


def test_calculator_pins_dense_energy_and_forces(monkeypatch):
    from ase import Atoms
    from loupdft.molecular_opt import NativeCalculator

    atoms = Atoms("OH2", positions=[[0, 0, 0.12], [0, 0.80, -0.45], [0, -0.74, -0.49]])
    atoms.calc = NativeCalculator(basis="cc-pvdz")
    forces = atoms.get_forces()
    energy = atoms.get_potential_energy()
    monkeypatch.setenv("LOUPDFT_GTO_FIT", "local")
    monkeypatch.setenv("LOUPDFT_GTO_K", "cosx")
    monkeypatch.setenv("LOUPDFT_GTO_LOCAL_K", "1e-5")
    monkeypatch.setenv("LOUPDFT_GTO_GPUS", "0,0")
    with pytest.raises(NotImplementedError, match="one GPU"):
        NativeCalculator(gpus=[0, 0])
    atoms.calc = NativeCalculator(basis="cc-pvdz", fit_method="auto", k_method="auto")
    np.testing.assert_allclose(atoms.get_forces(), forces, atol=1e-6)
    assert abs(atoms.get_potential_energy() - energy) < 1e-8


@pytest.mark.parametrize("xc", ["pbe", "r2scan0"])
def test_optimize_water_converges_and_reuses_orbitals(xc):
    from loupdft.molecular_opt import HARTREE_EV, BOHR_ANG, NativeCalculator, optimize
    calc = NativeCalculator(xc=xc, basis="cc-pvdz", grid_level=2)
    res = optimize(["O", "H", "H"], [[0, 0, 0.12], [0, 0.80, -0.45], [0, -0.74, -0.49]], calc=calc, fmax=0.01)
    assert res.converged
    assert np.abs(res.forces).max() < 0.01
    r = np.linalg.norm(res.positions[1:] - res.positions[0], axis=1)
    assert abs(r[0] - r[1]) < 1e-3 and 0.94 < r[0] < 0.99
    cycles = [h[2] for h in calc.history]
    assert max(cycles[2:]) < cycles[0]  # later SCFs start from the previous geometry's orbitals
    assert calc.history[-1][1] < 0.01 / (HARTREE_EV / BOHR_ANG)


@pytest.mark.parametrize("env", [
    {"LOUPDFT_GTO_CHOLESKY_W": "0"},
    {"LOUPDFT_GTO_HOST_WORK": "1"},
    {"LOUPDFT_GTO_HOST_WORK": "1", "LOUPDFT_GTO_HOST_B": "1"},
    {"LOUPDFT_GTO_DIRECT": "1", "LOUPDFT_GTO_RAW_CMAX": "20", "LOUPDFT_GTO_OCHUNK": "2"},
], ids=["eigh_w", "work_host", "work_host_b_host", "direct"])
def test_grad_jk_memory_modes_and_fitting_matrix(env, monkeypatch):
    """grad_jk under Cholesky W (default), symmetric M^-1/2 (CHOLESKY_W=0), host work arrays, host B, and direct
    mode against the default GPU run (and PySCF)."""
    from pyscf import gto
    mol = gto.M(atom=WATER, basis="cc-pvdz", verbose=0)
    monkeypatch.setenv("LOUPDFT_GTO_UNPACK_MB", "0.1")
    mf0 = _native(mol, "pbe0")
    g0 = mf0.nuc_grad()
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    mf = _native(mol, "pbe0")
    g = mf.nuc_grad()
    np.testing.assert_allclose(g, g0, atol=1e-11)
