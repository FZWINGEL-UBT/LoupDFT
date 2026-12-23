"""GIAO shielding of loupdft.molecular_nmr (PLAN.md section 12, stage 8) against PySCF's GIAO NMR module
(pyscf-properties): water, cc-pVDZ, PBE0 (coupled through exact exchange) and PBE (uncoupled), on the CPU.
The reference numbers are pyscf.prop.nmr.RKS (cphf=True) of PySCF 2.15.1; the module agrees to 3e-6 ppm
(and to 2e-6 ppm with pcSseg-1/pcSseg-2)."""

import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")

WATER = "O 0 0 0.12; H 0 0.76 -0.47; H 0 -0.76 -0.47"
REF = {
    "pbe0": ([[325.2606, 0.0, 0.0], [0.0, 361.1464, 0.0], [0.0, 0.0, 344.0342]], [343.4804, 31.6729, 31.6729]),
    "pbe": ([[322.9863, 0.0, 0.0], [0.0, 357.0690, 0.0], [0.0, 0.0, 345.3039]], [341.7864, 31.9499, 31.9499]),
}


@pytest.mark.parametrize("xc", ["pbe0", "pbe"])
def test_giao_water_matches_pyscf(xc):
    from pyscf import dft, gto

    from loupdft.molecular_nmr import giao_shielding

    mol = gto.M(atom=WATER, basis="cc-pvdz", verbose=0)
    mf = dft.RKS(mol)
    mf.xc = xc
    mf.grids.level = 3
    mf.conv_tol = 1e-12
    mf.kernel()
    sigma, parts = giao_shielding(mf, return_parts=True)
    tensor, iso = REF[xc]
    np.testing.assert_allclose(sigma[0], tensor, atol=2e-3)
    np.testing.assert_allclose(np.trace(sigma, axis1=1, axis2=2) / 3, iso, atol=2e-3)
    assert (parts["timings"]["cphf_iterations"] > 0) == (xc == "pbe0")
    try:
        from pyscf.prop import nmr
    except ImportError:
        return
    ref = nmr.RKS(mf)
    ref.cphf = True
    ref.conv_tol = 1e-11
    np.testing.assert_allclose(sigma, ref.kernel(), atol=1e-4)


def test_giao_displaced_molecule_atomic_terms():
    # The two pieces of the diamagnetic operator are not symmetric separately.
    from pyscf import gto
    from loupdft.molecular_nmr import _atom_terms

    mol = gto.M(atom="O 4.2 -.3 .5; H 4.014 .33 .7; H 3.9 -1.02 .1", basis="cc-pvtz", verbose=0)
    co = np.random.default_rng(15).normal(size=(mol.nao, mol.nelectron // 2))
    dm = co @ co.T
    dia, op = _atom_terms(mol, dm)
    ds, ps = _atom_terms(mol, dm, symmetry=True)
    np.testing.assert_allclose(ds, dia, atol=1e-10, rtol=0)
    np.testing.assert_allclose(ps, op, atol=1e-11, rtol=0)
    streamed, _ = _atom_terms(mol, dm, keep_h01=False, symmetry=True)
    np.testing.assert_allclose(streamed, dia, atol=1e-10, rtol=0)


def test_giao_density_fitted_two_electron_terms():
    """giao_2e="df" (the GIAO derivative J and K from three-centre integrals over the raised basis) against the
    exact four-centre libcint terms: methanol-like CH3OH, cc-pVDZ / cc-pVDZ-jkfit, PBE0."""
    from pyscf import dft, gto

    from loupdft.molecular_nmr import giao_shielding, jk_giao, jk_giao_df

    mol = gto.M(atom="C -0.047 0.663 0; O -0.047 -0.758 0; H -1.086 0.976 0; H 0.437 1.084 0.889; "
                     "H 0.437 1.084 -0.889; H 0.873 -1.049 0", basis="cc-pvdz", verbose=0)
    mf = dft.RKS(mol).density_fit(auxbasis="cc-pvdz-jkfit")
    mf.xc = "pbe0"
    mf.grids.level = 3
    mf.conv_tol = 1e-11
    mf.kernel()
    dm = mf.make_rdm1()
    vj, vk = jk_giao(mol, dm)
    vjd, vkd = jk_giao_df(mol, mf.with_df.auxmol, dm, mf.mo_coeff[:, mf.mo_occ > 0])
    assert np.abs(vjd - vj).max() < 1e-3 * np.abs(vj).max()
    assert np.abs(vkd - vk).max() < 5e-3 * np.abs(vk).max()
    iso = lambda t: np.trace(t, axis1=1, axis2=2) / 3
    exact = giao_shielding(mf, giao_2e="exact", tol=1e-9)
    fitted = giao_shielding(mf, tol=1e-9)  # default for a density-fitted mean field: "df"
    np.testing.assert_allclose(iso(fitted), iso(exact), atol=0.05)


def test_giao_df_far_from_centroid():
    """Two water molecules 30 Angstrom apart: shells far from the molecular centroid must stay finite in the
    raised Cartesian basis (_raised_basis previously fitted on points around the centroid and underflowed to NaN),
    and DF/DF shielding must remain gauge-invariant (matching the isolated water and exact/exact dimer)."""
    from pyscf import dft, gto

    from loupdft.molecular_nmr import giao_shielding, vxc_giao

    atom = ("O 0 0 -15.0; H 0 0.76 -15.59; H 0 -0.76 -15.59; "
            "O 0 0 15.0; H 0 0.76 14.41; H 0 -0.76 14.41")
    mol = gto.M(atom=atom, basis="cc-pvdz", verbose=0)
    mf_df = dft.RKS(mol).density_fit(auxbasis="cc-pvdz-jkfit")
    mf_df.xc = "pbe0"
    mf_df.grids.level = 3
    mf_df.conv_tol = 1e-11
    mf_df.kernel()
    fitted = giao_shielding(mf_df, giao_2e="df", tol=1e-9)
    assert np.all(np.isfinite(fitted))
    # single-precision vxc_giao products stay accurate far from the origin
    dm = mf_df.make_rdm1()
    v64 = vxc_giao(mf_df, dm, single=False)
    v32 = vxc_giao(mf_df, dm, single=True)
    assert np.abs(v32 - v64).max() < 2e-6
    mf_ex = dft.RKS(mol)
    mf_ex.xc = "pbe0"
    mf_ex.grids.level = 3
    mf_ex.conv_tol = 1e-11
    mf_ex.kernel()
    exact = giao_shielding(mf_ex, giao_2e="exact", tol=1e-9)
    iso = lambda t: np.trace(t, axis1=1, axis2=2) / 3
    np.testing.assert_allclose(iso(fitted), iso(exact), atol=0.05)
    np.testing.assert_allclose(iso(fitted)[:3], iso(fitted)[3:], atol=0.01)


@pytest.mark.parametrize("kind,atom,basis", [
    ("pbe0", "H 0 0 0; H 0 0 0.74", "sto-3g"),
    ("pbe0", "He 0 0 0", "sto-3g"),
    ("rhf", "H 0 0 0; H 0 0 0.74", "cc-pvdz"),
    ("hf_rks", "C 0 0 0; O 0 0 1.128", "cc-pvdz"),
])
def test_giao_zero_rhs_axis_and_hf(kind, atom, basis):
    """Linear molecules along z and single atoms have zero CPHF RHS on one or all field axes; RHF and RKS(xc='hf')
    have no XC matrix. None should divide by zero or fail."""
    from pyscf import dft, gto, scf

    from loupdft.molecular_nmr import giao_shielding

    mol = gto.M(atom=atom, basis=basis, verbose=0)
    if kind == "rhf":
        mf = scf.RHF(mol)
    else:
        mf = dft.RKS(mol)
        mf.xc = "hf" if kind == "hf_rks" else kind
        mf.grids.level = 3
    mf.conv_tol = 1e-12
    mf.kernel()
    sigma = giao_shielding(mf, tol=1e-10)
    assert np.all(np.isfinite(sigma))
    try:
        from pyscf.prop import nmr
    except ImportError:
        return
    ref = nmr.RHF(mf) if kind == "rhf" else nmr.RKS(mf)
    ref.cphf = True
    ref.conv_tol = 1e-11
    np.testing.assert_allclose(sigma, ref.kernel(), atol=1e-4)


@pytest.mark.parametrize("smallest", [5e-8, 1.5e-7, 1e-4])
def test_shielding_auxbasis_near_dependence(smallest):
    from pyscf import gto
    from loupdft.molecular_nmr import _shielding_auxbasis

    # Two normalized s Gaussians: eigenvalues 1 +/- exp(-R^2/2).
    distance = np.sqrt(-2 * np.log1p(-smallest))
    mol = gto.M(atom=[("H", (0, 0, 0)), ("H", (0, 0, distance))], unit="Bohr",
                basis={"H": [[0, [1., 1.]]]}, verbose=0)
    fixed = "def2-universal-jkfit"
    if smallest < 1e-7:
        with pytest.warns(UserWarning, match="near-linearly-dependent"):
            assert _shielding_auxbasis(mol, fixed) == "etb"
    else:
        assert _shielding_auxbasis(mol, fixed) == fixed


@pytest.mark.parametrize("atom", ["C1 0 0 0; O 0 0 1.14", "Na 0 0 0; Cl 0 0 2.4", "Fe 0 0 0"])
def test_projected_occupied_minao_density(atom):
    from pyscf import gto, scf
    from loupdft.gto_scf import _project_minao

    mol = gto.M(atom=atom, basis="def2-svp", verbose=0)
    x = _project_minao(mol)
    np.testing.assert_allclose(x @ x.T, scf.hf.init_guess_by_minao(mol), atol=1e-10, rtol=1e-10)


def test_auxiliary_shells_are_independent_of_geometry_and_edits():
    from pyscf import df, gto
    from loupdft.gto_scf import _make_auxmol

    name = "def2-universal-jkfit"
    for distance in (0.85, 1.24):
        mol = gto.M(atom=f"O 0 0 0; H1 0 .76 -.47; H2 0 -{distance} -.47", basis="cc-pvdz", verbose=0)
        mol.set_common_origin((distance, .1, -.2))
        ref = df.addons.make_auxmol(mol, name)
        aux = _make_auxmol(mol, name)
        assert aux.basis == ref.basis and aux._basis == ref._basis
        for field in ("_atm", "_bas", "_env"):
            np.testing.assert_array_equal(getattr(aux, field), getattr(ref, field))
        aux._basis["O"][0][1][0] = 0


def test_local_auxiliary_file_overrides_packaged_name(tmp_path, monkeypatch):
    from pyscf import gto
    from loupdft.gto_scf import _make_auxmol

    monkeypatch.chdir(tmp_path)
    name = "def2-universal-jkfit"
    mol = gto.M(atom="H 0 0 0; H 0 0 1", basis="sto-3g", verbose=0)
    assert _make_auxmol(mol, name).nao > 2
    (tmp_path / name).write_text("#BASIS SET\nH S\n  1.25 1.0\nEND\n")
    aux = _make_auxmol(mol, name)
    assert aux.nao == 2
    np.testing.assert_array_equal(aux.bas_exp(0), [1.25])


def test_minao_reuses_atoms_not_geometry():
    from pyscf import gto, scf
    from loupdft.gto_scf import _project_minao

    for distance in (0.85, 1.24):
        mol = gto.M(atom=f"O 0 0 0; H1 0 .76 -.47; H2 0 -{distance} -.47", basis="cc-pvdz", verbose=0)
        x = _project_minao(mol)
        np.testing.assert_allclose(x @ x.T, scf.hf.init_guess_by_minao(mol), atol=1e-10, rtol=1e-10)


def test_full_minao_preserves_labelled_atoms_and_reprojects_geometry():
    from pyscf import gto, scf
    from loupdft.gto_scf import _minao_density

    for distance in (0.85, 1.24):
        mol = gto.M(atom=f"O 0 0 0; H1 0 .76 -.47; H2 0 -{distance} -.47",
                    basis={"O": "cc-pvdz", "H1": "sto-3g", "H2": "def2-svp"}, verbose=0)
        ref = scf.hf.init_guess_by_minao(mol)
        dm = _minao_density(mol)
        np.testing.assert_array_equal(dm.mo_occ, ref.mo_occ)
        np.testing.assert_allclose(dm.mo_coeff, ref.mo_coeff, rtol=0, atol=1e-13)
        np.testing.assert_allclose(dm, ref, rtol=0, atol=1e-13)


@pytest.mark.parametrize("atom, basis, ecp", [
    ("H 0 0 0; F 0 0 .94; ghost-H 1 0 0", "cc-pvdz", {}),
    ("H 0 0 0; I 0 0 1.61", "def2-svp", {"I": "def2-svp"}),
])
def test_full_minao_general_projection_for_ghost_and_ecp(atom, basis, ecp):
    from pyscf import gto, scf
    from loupdft.gto_scf import _minao_density

    mol = gto.M(atom=atom, basis=basis, ecp=ecp, verbose=0)
    np.testing.assert_allclose(_minao_density(mol), scf.hf.init_guess_by_minao(mol), rtol=0, atol=1e-13)


def test_minao_retains_pyscf_overlap_cutoff():
    from pyscf import gto
    from loupdft.gto_scf import _project_minao

    # The antisymmetric mode falls below the projection cutoff even
    # though the unshifted AO overlap admits a Cholesky factorization.
    mol = gto.M(atom="H 0 0 0; H 0 0 0.0005", unit="Bohr", basis="cc-pvdz", verbose=0)
    assert _project_minao(mol) is None


def test_giao_ecp_and_open_shell():
    """An effective core potential adds its GIAO derivative to h1 (HI, def2-SVP with its ECP on iodine: PySCF
    pyscf.prop.nmr 31.4471 / 460.0935 ppm; without the term 32.21 / 454.42); shielding() loads the basis's ECP;
    open-shell mean fields are refused."""
    from pyscf import dft, gto

    from loupdft.molecular_nmr import giao_shielding, shielding

    mol = gto.M(atom="H 0 0 0; I 0 0 1.61", basis="def2-svp", ecp={"I": "def2-svp"}, unit="Angstrom", verbose=0)
    mf = dft.RKS(mol, xc="pbe0")
    mf.grids.level = 3
    mf.conv_tol = 1e-11
    mf.kernel()
    iso = np.trace(giao_shielding(mf, giao_2e="exact"), axis1=1, axis2=2) / 3
    np.testing.assert_allclose(iso, [31.4471, 460.0935], atol=2e-3)
    _, iso2 = shielding(["H", "I"], [[0, 0, 0], [0, 0, 1.61]], basis="def2-svp", auxbasis=None, device="cpu")
    np.testing.assert_allclose(iso2, iso, atol=2e-3)
    m2 = gto.M(atom="O 0 0 0; H 0 0 0.97", basis="sto-3g", spin=1, verbose=0)
    with pytest.raises(NotImplementedError):
        giao_shielding(dft.RKS(m2, xc="pbe").run())
