"""NMR shielding tensors (GIPAW, PLAN.md section 12): the GIPAW data of the UPF reader, the all-electron core
term, and the GPU module against the NumPy reference (loupdft/pyref/nmr.py) and against QE-GIPAW 7.5.

The data sets are the norm-conserving Troullier-Martins GIPAW files of QE-GIPAW's tests/NMR/NC (UPF v2,
tools/collect_pseudos.sh)."""

from __future__ import annotations

import numpy as np
import pytest

from tests import util

A = 4.6415377  # alpha-quartz of QE-GIPAW's tests/NMR/NC (Bohr, fractional)
CELL = A * np.array([[1.0, -1.7320581, 0.0], [1.0, 1.7320581, 0.0], [0.0, 0.0, 2.2]])
FRAC = np.array([[0.4701, 0.0, 0.3333333333], [0.0, 0.4701, 0.6666666667], [-0.4701, -0.4701, 0.0],
                 [0.4139, 0.2674, 0.2144], [-0.2674, 0.1465, 0.5477333333], [-0.1465, -0.4139, 0.8810666667],
                 [0.2674, 0.4139, -0.2144], [0.1465, -0.2674, 0.4522666667], [-0.4139, -0.1465, 0.1189333333]])
ATOM_SPECIES = [0, 0, 0, 1, 1, 1, 1, 1, 1]


def gipaw_upf(el: str) -> str:
    p = util.PSEUDO_DIR / f"{el}.pbe-tm-gipaw.UPF2"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run tools/collect_pseudos.sh")
    return str(p)


def test_gipaw_reader_and_core_term():
    from loupdft.pyref.nmr import core_sigma
    from loupdft.pyref.upf import read_upf

    si, o = read_upf(gipaw_upf("Si")), read_upf(gipaw_upf("O"))
    assert si.has_gipaw and o.has_gipaw and not si.paw_as_gipaw
    assert [g["label"] for g in si.gipaw_orbitals] == ["3S", "4S", "3P", "4P", "3D", "4D"]
    assert [g["l"] for g in o.gipaw_orbitals] == [0, 0, 1, 1]
    assert all(g["rc"] == pytest.approx(2.0) for g in si.gipaw_orbitals)
    assert all(g["rc"] == pytest.approx(1.45) for g in o.gipaw_orbitals)
    # (the converted files carry the occupation in the label attribute: test n and l)
    assert [(c["n"], c["l"]) for c in si.gipaw_core] == [(1, 0), (2, 0), (2, 1)]
    # QE-GIPAW 7.5 prints 837.91 and 270.67 ppm
    assert core_sigma(si) == pytest.approx(837.91, abs=0.01)
    assert core_sigma(o) == pytest.approx(270.67, abs=0.01)


def _quartz_system(ecut, kpts):
    from loupdft.system import System

    return System(CELL, [gipaw_upf("Si"), gipaw_upf("O")], ATOM_SPECIES, FRAC, ecut, kpts=kpts, xc="pbe_qe",
                  nbands=28, nmr=1)


@pytest.mark.slow
@pytest.mark.parametrize("kpoint", [(1 / 6, 1 / 6, 1 / 6), (0., 0., 0.)])
def test_nmr_gpu_matches_reference(kpoint):
    """The dense reference differentiates the projectors by central differences,
    including the nonzero p-channel velocity at k+G=0."""
    from loupdft.pyref.nmr import NmrReference
    from loupdft.pyref.upf import read_upf

    ecut, k = 10.0, np.array([kpoint])
    with _quartz_system(ecut, k) as s:
        s.scf(scf_etol=1e-12, scf_rtol=1e-10, scf_max_iter=150)
        g = s.nmr(q=0.01)
        veff = s.array("veff", np.float64, (s.nfft,))
        dims = s.fft_dims
    ref = NmrReference(CELL, [read_upf(gipaw_upf("Si")), read_upf(gipaw_upf("O"))], ATOM_SPECIES, FRAC, ecut, k,
                       np.ones(1), veff, dims, 24).run(q=0.01)
    np.testing.assert_allclose(g["fsum"], ref["fsum"], atol=1e-6)
    np.testing.assert_allclose(g["chi_pgv"], ref["chi"]["pGv"], rtol=1e-4, atol=1e-10)
    np.testing.assert_allclose(g["chi_vgv"], ref["chi"]["vGv"], rtol=1e-4, atol=1e-10)
    # the GPU module reports [atom][b][a] (QE-GIPAW's order), the reference [atom][a][b]
    for name in ("bare", "para", "dia"):
        np.testing.assert_allclose(g[name], np.swapaxes(ref["sigma_" + name], 1, 2), atol=2e-3, err_msg=name)
    np.testing.assert_allclose(g["core"], ref["sigma_core"], atol=1e-6)


def _kmesh(n):
    k = np.array([[(i + 0.5) / n, (j + 0.5) / n, (l + 0.5) / n] for i in range(n) for j in range(n) for l in range(n)])
    return k - np.round(k)


@pytest.mark.slow
def test_nmr_quartz_matches_qe_gipaw():
    """Alpha-quartz of QE-GIPAW's tests/NMR/NC (50 Ry, shifted 3x3x3, q = 0.01): the numbers gipaw.x 7.5 prints
    (verbosity 'high', 10 irreducible k-points; here the full mesh without symmetry). Gate: 0.1 ppm per atom."""
    with _quartz_system(25.0, _kmesh(3)) as s:
        s.scf(scf_etol=1e-12, scf_rtol=1e-10, scf_max_iter=150)
        n = s.nmr(q=0.01)
    np.testing.assert_allclose(np.diag(n["fsum"]), [-47.7256, -47.7197, -47.7279], atol=2e-4)
    iso = lambda t: np.trace(t, axis1=-2, axis2=-1) / 3
    qe_total = [440.18, 440.18, 440.34, 223.54, 223.50, 223.49, 223.54, 223.50, 223.49]
    np.testing.assert_allclose(iso(n["total"]), qe_total, atol=0.1)
    np.testing.assert_allclose(iso(n["bare"]), [-27.90] * 3 + [23.75, 23.74, 23.72] * 2, atol=0.02)
    np.testing.assert_allclose(iso(n["dia"]), [5.42] * 3 + [7.73] * 6, atol=0.01)
    np.testing.assert_allclose(n["bare"][0], [[-27.3066, 1.2677, 0.3520], [1.2615, -28.7622, 0.2064],
                                              [-0.9377, -0.5355, -27.6357]], atol=2e-3)
    # chi_bare vGv, 1e-6 cm^3/mol per cell mole
    mol = abs(np.linalg.det(CELL)) * 0.529177210903e-8 ** 3 * 6.02214076e23 * 1e6
    np.testing.assert_allclose(np.diag(n["chi_vgv"]) * mol, [-64.7426, -64.7723, -64.7083], atol=0.01)
    np.testing.assert_allclose(np.diag(n["shape"]), [8.4332, 8.4441, 8.4125], atol=0.02)


def test_nmr_symmetric_wedge_matches_full_mesh():
    """Diamond Si (inversion with a translation), Gamma-centred 4x4x4: the NMR passes on the irreducible wedge
    (8 k, all seven passes, symmetrised tensors) against the full mesh (64 k, time reversal). The full mesh's two
    atoms differ at O(q^2) (fixed q directions); the wedge gives their mean."""
    from loupdft.system import System

    a = 10.26
    cell = 0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    frac = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    n = 4
    k = np.array([[i / n, j / n, l / n] for i in range(n) for j in range(n) for l in range(n)])
    out = {}
    for name, kw in (("full", dict(kpts=k - np.round(k))),
                     ("sym", dict(kmesh=(n, n, n), kshift=(0, 0, 0), symmetry=True, symmetry_all_translations=1))):
        with System(cell, [gipaw_upf("Si")], [0, 0], frac, 15.0, **kw, xc="pbe_qe", nbands=8, nmr=1) as s:
            s.scf(scf_etol=1e-12, scf_rtol=1e-10, scf_max_iter=150)
            out[name] = s.nmr()
    full, sym = out["full"], out["sym"]
    assert full["time_reversal"] and not sym["time_reversal"]
    assert sym["k_chunk"] == 8
    for t in ("total", "bare", "para", "dia"):
        mean = 0.5 * (full[t][0] + full[t][1])
        np.testing.assert_allclose(sym[t][0], mean, atol=2e-3, err_msg=t)
        np.testing.assert_allclose(sym[t][1], mean, atol=2e-3, err_msg=t)
    # Mean trace/3 from NmrReference on the eight weighted k-points (central-difference velocity).
    np.testing.assert_allclose(np.diag(sym["total"][0]), 176.81669, atol=0.05)  # isotropic (Td site)
    np.testing.assert_allclose(sym["chi_pgv"], full["chi_pgv"], atol=1e-9)  # chi 2.5e-5, off-diagonal noise 2e-11


def test_nmr_molecule_in_box_matches_qe_gipaw():
    """CH4 in an 18 Bohr cube at Gamma (complex wavefunctions), 50 Ry, q = 0.01: the per-atom terms QE-GIPAW 7.5
    prints (verbosity 'high'): bare C 16.27 / H 30.42, para C -34.12, dia C 3.72 / H 0.42, core C 200.33, shape
    0.30, total C 186.51 / H 31.14."""
    from loupdft.system import System

    d = 1.189341
    frac = np.array([[0, 0, 0], [d, d, d], [-d, -d, d], [-d, d, -d], [d, -d, -d]]) / 18.0
    with System(18.0 * np.eye(3), [gipaw_upf("C"), gipaw_upf("H")], [0, 1, 1, 1, 1], frac, 25.0, kpts=[[0, 0, 0]],
                xc="pbe_qe", nbands=8, nmr=1, real_gamma=0) as s:
        s.scf(scf_etol=1e-12, scf_rtol=1e-10, scf_max_iter=150)
        n = s.nmr()
    iso = lambda t: np.trace(t, axis1=-2, axis2=-1) / 3
    np.testing.assert_allclose(iso(n["bare"])[:2], [16.27, 30.42], atol=0.01)
    np.testing.assert_allclose(iso(n["para"])[:2], [-34.12, 0.0], atol=0.01)
    np.testing.assert_allclose(iso(n["dia"])[:2], [3.72, 0.42], atol=0.01)
    np.testing.assert_allclose(n["core"][:2], [200.33, 0.0], atol=0.01)
    np.testing.assert_allclose(iso(n["total"]), [186.51] + [31.14] * 4, atol=0.02)
    np.testing.assert_allclose(iso(n["shape"]), 0.30, atol=0.01)


def _quartz_files(kind):
    """Si and O data sets: "us" = the norm-conserving Si with QE-GIPAW's ultrasoft O (rrkjus, tests/NMR/US);
    "paw" = QE-GIPAW's PAW pair of tests/NMR/PAW (PBEsol-made; run here with PBE in both codes)."""
    names = {"us": ["Si.pbe-tm-gipaw.UPF2", "O.pbe-rrkjus-gipaw-dc.UPF2"],
             "paw": ["Si.GGA-PBESOL-paw.UPF", "O.GGA-PBESOL-paw.UPF"]}[kind]
    files = [util.PSEUDO_DIR / n for n in names]
    for f in files:
        if not f.exists():
            raise FileNotFoundError(f"{f} missing: run tools/collect_pseudos.sh")
    return [str(f) for f in files]


def _us_quartz_system(ecut, kpts, kind="us", rho_factor=10.0):
    from loupdft.system import System

    return System(CELL, _quartz_files(kind), ATOM_SPECIES, FRAC, ecut, kpts=kpts, xc="pbe_qe", nbands=28,
                  ecut_rho=rho_factor * ecut, nmr=1)


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["us", "paw"])
def test_nmr_ultrasoft_gpu_matches_reference(kind):
    """Ultrasoft and PAW quartz at one k-point: the GPU module against the dense reference (generalized
    eigenproblems, the screened D of the SCF; PAW: the partial waves as GIPAW orbitals out to cutoff_r), term by
    term. The GPU's bare holds the reference's three currents."""
    from loupdft.pyref.nmr import NmrReference
    from loupdft.pyref.upf import read_upf

    ecut, k = 10.0, np.array([[1 / 6, 1 / 6, 1 / 6]])
    upfs = [read_upf(f) for f in _quartz_files(kind)]
    nm = max(sum(2 * l + 1 for l in u.beta_l) for u in upfs)
    with _us_quartz_system(ecut, k, kind) as s:
        s.scf(scf_etol=1e-12, scf_rtol=1e-10, scf_max_iter=150)
        g = s.nmr(q=0.01)
        veff = s.array("veff", np.float64, (s.nfft,))
        dims = s.fft_dims
        dmat = s.array("nl_dmat", np.float64, (len(ATOM_SPECIES), nm, nm))
    ref = NmrReference(CELL, upfs, ATOM_SPECIES, FRAC, ecut, k, np.ones(1), veff, dims, 24, dmat=dmat).run(q=0.01)
    np.testing.assert_allclose(g["chi_pgv"], ref["chi"]["pGv"], rtol=1e-4, atol=1e-10)
    np.testing.assert_allclose(g["chi_vgv"], ref["chi"]["vGv"], rtol=1e-4, atol=1e-10)
    tr = lambda t: np.swapaxes(t, 1, 2)
    bare = ref["sigma_bare"] + ref["sigma_bare_oo"] + ref["sigma_bare_lq"]
    np.testing.assert_allclose(g["bare"], tr(bare), atol=2e-3, err_msg="bare")
    for name in ("para", "para_oo", "para_lq", "dia"):
        np.testing.assert_allclose(g[name], tr(ref["sigma_" + name]), atol=2e-3, err_msg=name)
    assert np.abs(ref["sigma_para_lq"][3:]).max() > 10.0  # the ultrasoft terms are there


@pytest.mark.slow
def test_nmr_ultrasoft_quartz_matches_qe_gipaw():
    """Quartz with the ultrasoft oxygen at 40 / 400 Ry, shifted 3x3x3, q = 0.01, against gipaw.x 7.5 (verbosity
    'high'; its bare holds the occupied-space and L_R Q_R currents, para_oo and para_lq are printed apart).
    Every term within 0.01 ppm except O para (-0.28) and O para_lq (+0.21), whose sum agrees to 0.07; totals
    within 0.1. (At 20 Ry the norm-conserving quartz shows the same 0.15-0.2 ppm para offset against QE-GIPAW:
    a cutoff effect of the on-site term, not of the ultrasoft one.)"""
    with _us_quartz_system(20.0, _kmesh(3)) as s:
        s.scf(scf_etol=1e-12, scf_rtol=1e-10, scf_max_iter=150)
        n = s.nmr(q=0.01)
    iso = lambda t: np.trace(t, axis1=-2, axis2=-1) / 3
    six = lambda a, b, c: [a, b, c] * 2
    np.testing.assert_allclose(iso(n["total"]), [431.26, 431.26, 431.40] + six(223.58, 223.56, 223.54), atol=0.1)
    np.testing.assert_allclose(iso(n["bare"]), [-28.78] * 3 + six(64.16, 64.16, 64.15), atol=0.01)
    np.testing.assert_allclose(iso(n["dia"]), [5.44] * 3 + [17.70] * 6, atol=0.01)
    np.testing.assert_allclose(iso(n["para_oo"]), [-11.08, -11.08, -11.09] + [-1.71] * 6, atol=0.01)
    np.testing.assert_allclose(iso(n["para"])[:3], [-366.73, -366.73, -366.58], atol=0.05)
    np.testing.assert_allclose(iso(n["para_lq"])[:3], [-13.51] * 3, atol=0.01)
    np.testing.assert_allclose(iso(n["para"] + n["para_lq"])[3:], np.array(six(-6.92, -6.94, -6.94)) - 128.74,
                               atol=0.1)
    np.testing.assert_allclose(n["bare"][0], [[-28.1772, 1.3003, 0.2864], [1.2945, -29.6730, 0.1696],
                                              [-0.8900, -0.5078, -28.5027]], atol=2e-3)
    mol = abs(np.linalg.det(CELL)) * 0.529177210903e-8 ** 3 * 6.02214076e23 * 1e6
    np.testing.assert_allclose(np.diag(n["chi_vgv"]) * mol, [-62.8210, -62.8671, -62.7333], atol=0.02)
    np.testing.assert_allclose(np.diag(n["shape"]), [8.0156, 8.0326, 7.9835], atol=0.02)


@pytest.mark.slow
def test_nmr_paw_quartz_matches_qe_gipaw():
    """Quartz with QE-GIPAW's PAW pair (tests/NMR/PAW) run in PBE at 40 / 240 Ry, shifted 3x3x3, q = 0.01, against
    gipaw.x 7.5 built on QE 7.6 (input_dft = 'PBE'; the same build reproduces the test's PBEsol reference to
    0.01 ppm; the bundled gipaw.x built on a modified QE 7.5 stops on 'S matrix not positive definite', as
    does QE at ecutrho 400 here). SCF -390.41127798 Ry in both; every term within 0.05 ppm, totals 0.04."""
    with _us_quartz_system(20.0, _kmesh(3), "paw", rho_factor=6.0) as s:
        e = s.scf(scf_etol=1e-12, scf_rtol=1e-10, scf_max_iter=150)["energy"]
        n = s.nmr(q=0.01)
    assert abs(2 * e - -390.41127798) < 2e-6
    iso = lambda t: np.trace(t, axis1=-2, axis2=-1) / 3
    six = lambda a, b, c: [a, b, c] * 2
    qe = {"bare": [-21.22] * 3 + six(57.15, 57.15, 57.14),
          "para": [-364.55, -364.55, -364.41] + six(-6.67, -6.69, -6.69),
          "para_oo": [-6.67] * 3 + six(-3.78, -3.77, -3.78),
          "para_lq": [-15.00, -15.00, -15.01] + [-123.20] * 6,
          "dia": [4.53] * 3 + [21.50] * 6,
          "total": [438.91, 438.91, 439.05] + six(223.24, 223.22, 223.20)}
    for name, ref in qe.items():
        np.testing.assert_allclose(iso(n[name]), ref, atol=0.06, err_msg=name)
    np.testing.assert_allclose(n["bare"][0], [[-20.6478, 1.2112, 0.2715], [1.2062, -22.0435, 0.1602],
                                              [-0.8249, -0.4703, -20.9773]], atol=5e-3)
    mol = abs(np.linalg.det(CELL)) * 0.529177210903e-8 ** 3 * 6.02214076e23 * 1e6
    np.testing.assert_allclose(np.diag(n["chi_vgv"]) * mol, [-64.4759, -64.5216, -64.3958], atol=0.02)
    np.testing.assert_allclose(np.diag(n["shape"]), [8.1654, 8.1811, 8.1375], atol=0.02)
