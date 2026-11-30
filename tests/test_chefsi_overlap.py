"""CheFSI with an overlap operator (ultrasoft and PAW data sets): the filter is a polynomial of S^-1 H with
S^-1 by Woodbury (Hamiltonian::apply_s_inv). Against the double-precision LOBPCG solver."""

import numpy as np
import pytest

from loupdft._lib import LoupDFTError
from loupdft.system import System

import util
from test_paw import BUILD as PAW_BUILD, si2
from test_ultrasoft import gold_pair

TIGHT = dict(scf_etol=1e-11, scf_rtol=1e-9, scf_max_iter=150)


def run(build, structure, scf_args, solver, degree=0):
    extra = dict(eigensolver="chefsi", chefsi_degree=degree) if solver == "chefsi" else {}
    with System(precision="double", **build, **extra, **structure) as s:
        r = s.scf(**scf_args, eig_iter=1 if solver == "chefsi" else 6)
        assert r["converged"]
        return r, s.forces()


def paw_build():
    k, w = util.monkhorst_pack(2, 2, 2)
    return dict(kpts=k, weights=w, symmetry=False, **PAW_BUILD)


@pytest.mark.parametrize("case", ["paw", "ultrasoft"])
def test_the_woodbury_inverse_undoes_the_overlap(case):
    # q is indefinite for the PAW set (eigenvalues from -9.2 to 0.008) and singular for the ultrasoft one
    if case == "paw":
        build, st = paw_build(), si2()
    else:
        k, w = util.monkhorst_pack(1, 2, 2)
        build, st = dict(ecut=12.5, ecut_rho=100.0, kpts=k, weights=w, xc="lda_pz", nbands=18), gold_pair()
    with System(precision="double", eigensolver="chefsi", **build, **st) as s:
        rng = np.random.default_rng(5)
        x = np.zeros((s.nk, 3, s.npw_pad), complex)
        for ik in range(s.nk):
            m = s.npw(ik)
            x[ik, :, :m] = rng.normal(size=(3, m)) + 1j * rng.normal(size=(3, m))
        sx = s.op("apply_s", x, np.complex128, x.shape)
        assert np.abs(sx - x).max() > 1e-2
        y = s.op("apply_s_inv", sx, np.complex128, x.shape)
        z = s.op("apply_s", s.op("apply_s_inv", x, np.complex128, x.shape), np.complex128, x.shape)
        # (the PAW set's S has eigenvalues of -0.004: a condition number near 300)
        tol = 1e-9 if case == "paw" else 1e-11
        assert np.abs(y - x).max() < tol and np.abs(z - x).max() < tol


def test_chefsi_refuses_an_indefinite_overlap():
    # JTH 1.1 silicon: S has one negative eigenvalue per atom (-0.004, at any cutoff). H x = eps S x then has
    # complex eigenvalue pairs and a Chebyshev filter of S^-1 H amplifies them: the solver must say so
    # (the inertia of the Woodbury matrix counts the directions).
    with System(precision="double", eigensolver="chefsi", **paw_build(), **si2()) as s:
        with pytest.raises(LoupDFTError, match="indefinite"):
            s.scf(**TIGHT, eig_iter=1)


@pytest.mark.parametrize("nspin", [1, 2])
def test_chefsi_with_an_ultrasoft_metal_reaches_the_lobpcg_energy(nspin):
    k, w = util.monkhorst_pack(1, 2, 2)
    build = dict(ecut=12.5, ecut_rho=100.0, kpts=k, weights=w, xc="lda_pz", nbands=18, nspin=nspin,
                 smearing="marzari-vanderbilt")
    args = dict(smearing_width=0.02, **TIGHT)
    if nspin == 2:
        args["start_mag:0"] = 0.3
    ref, fref = run(build, gold_pair(), args, "lobpcg")
    r, f = run(build, gold_pair(), args, "chefsi")
    assert abs(r["energy"] - ref["energy"]) < 1e-9, r["energy"] - ref["energy"]
    occ = ref["occupations"] > 1e-6
    assert np.abs((r["eigenvalues"] - ref["eigenvalues"])[occ]).max() < 1e-8
    assert np.abs(f["forces"] - fref["forces"]).max() < 1e-7


def test_chefsi_with_paw_iron_reaches_the_lobpcg_energy():
    # JTH 1.1 Fe (18 projectors, q indefinite, S positive definite), two spins, the cell of tests/test_paw.py
    cell = 5.3 * np.array([[1.0, 0.03, 0.0], [0.0, 1.0, 0.02], [0.01, 0.0, 1.04]])
    frac = np.array([[0.0, 0.0, 0.0], [0.53, 0.48, 0.51]])
    st = dict(cell=cell, species=[util.upf("Fe_paw")], atom_species=[0, 0], frac=frac)
    k, w = util.monkhorst_pack(2, 2, 2)
    build = dict(kpts=k, weights=w, symmetry=False, ecut=15.0, ecut_rho=60.0, xc="pbe_qe", nbands=24, nspin=2,
                 smearing="gaussian")
    args = dict(smearing_width=0.05, mix_alpha=0.5, **TIGHT, **{"start_mag:0": 0.5})
    ref, fref = run(build, st, args, "lobpcg")
    r, f = run(build, st, args, "chefsi")
    assert abs(r["energy"] - ref["energy"]) < 1e-9, r["energy"] - ref["energy"]
    assert abs(r["e_paw"] - ref["e_paw"]) < 1e-8 and abs(r["magnetization"] - ref["magnetization"]) < 1e-6
    occ = ref["occupations"] > 1e-6
    assert np.abs((r["eigenvalues"] - ref["eigenvalues"])[occ]).max() < 1e-8
    assert np.abs(f["forces"] - fref["forces"]).max() < 1e-7


@pytest.mark.parametrize("case", ["norm-conserving", "ultrasoft"])
def test_chefsi_with_real_wavefunctions_at_gamma_equals_complex_ones(case):
    k, w = util.monkhorst_pack(1, 1, 1)
    if case == "norm-conserving":
        st = util.triclinic_sio()
        build, args = dict(ecut=12.0, xc="pbe", nbands=14), dict(TIGHT)
    else:  # Au2, the cell of tests/test_ultrasoft.py
        st = dict(cell=5.7525 * np.eye(3), species=[util.upf("Au_us")], atom_species=[0, 0],
                  frac=np.array([[0, 0, 0], [0.52, 0.47, 0.5]]))
        build = dict(ecut=12.5, ecut_rho=100.0, xc="lda_pz", nbands=18, smearing="marzari-vanderbilt")
        args = dict(smearing_width=0.02, **TIGHT)
    out = {}
    for rg in (1, 0):
        with System(kpts=k, weights=w, symmetry=False, precision="double", eigensolver="chefsi", chefsi_degree=0,
                    real_gamma=rg, **build, **st) as s:
            assert s.get_i("real_gamma") == rg
            r = s.scf(**args, eig_iter=1)
            assert r["converged"]
            out[rg] = (r, s.forces_and_stress())
    (r1, d1), (r0, d0) = out[1], out[0]
    assert abs(r1["energy"] - r0["energy"]) < 1e-9, r1["energy"] - r0["energy"]
    assert np.abs(d1["forces"] - d0["forces"]).max() < 1e-7
    assert np.abs(d1["stress"] - d0["stress"]).max() < 1e-9
    # and against LOBPCG with real wavefunctions
    with System(kpts=k, weights=w, symmetry=False, precision="double", real_gamma=1, **build, **st) as s:
        ref = s.scf(**args)
    assert abs(r1["energy"] - ref["energy"]) < 1e-9, r1["energy"] - ref["energy"]


@pytest.mark.parametrize("case", ["silicon", "gold", "gold-real", "iron-paw"])
def test_chefsi_with_the_filter_in_single_precision_reaches_the_double_precision_energy(case):
    # precision = "mixed": the polynomial acts on the residual's part of the block in single precision
    # (Chefsi::filter_single); the result must not carry single-precision errors
    args = dict(TIGHT)
    if case == "silicon":
        k, w = util.monkhorst_pack(2, 2, 2)
        st, build = util.silicon(displace=0.02), dict(ecut=12.0, kpts=k, weights=w, nbands=8, xc="pbe", symmetry=False)
    elif case == "iron-paw":
        cell = 5.3 * np.array([[1.0, 0.03, 0.0], [0.0, 1.0, 0.02], [0.01, 0.0, 1.04]])
        st = dict(cell=cell, species=[util.upf("Fe_paw")], atom_species=[0, 0],
                  frac=np.array([[0.0, 0.0, 0.0], [0.53, 0.48, 0.51]]))
        k, w = util.monkhorst_pack(2, 2, 2)
        build = dict(kpts=k, weights=w, symmetry=False, ecut=15.0, ecut_rho=60.0, xc="pbe_qe", nbands=24, nspin=2,
                     smearing="gaussian")
        args.update(smearing_width=0.05, mix_alpha=0.5, **{"start_mag:0": 0.5})
    else:
        real = case == "gold-real"
        k, w = util.monkhorst_pack(1, 1, 1) if real else util.monkhorst_pack(1, 2, 2)
        st = gold_pair()
        build = dict(ecut=12.5, ecut_rho=100.0, kpts=k, weights=w, xc="lda_pz", nbands=18, symmetry=False,
                     smearing="marzari-vanderbilt", real_gamma=1 if real else 0)
        args.update(smearing_width=0.02)
    out = {}
    for precision in ("double", "mixed"):
        with System(precision=precision, eigensolver="chefsi", chefsi_degree=0, profile=1, **build, **st) as s:
            r = s.scf(**args, eig_iter=1)
            assert r["converged"]
            out[precision] = (r, s.forces(), s.profile())
    (d, fd, pd), (m, fm, pm) = out["double"], out["mixed"]
    assert "single" in pm and abs(m["iterations"] - d["iterations"]) <= 2
    assert abs(m["energy"] - d["energy"]) < 1e-9, m["energy"] - d["energy"]
    occ = d["occupations"] > 1e-6
    assert np.abs((m["eigenvalues"] - d["eigenvalues"])[occ]).max() < 1e-8
    assert np.abs(fm["forces"] - fd["forces"]).max() < 1e-7
