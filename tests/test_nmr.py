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
                  nbands=28)


@pytest.mark.slow
def test_nmr_gpu_matches_reference():
    """One k-point at a low cutoff: every term of the GPU module against the dense NumPy reference."""
    from loupdft.pyref.nmr import NmrReference
    from loupdft.pyref.upf import read_upf

    ecut, k = 10.0, np.array([[1 / 6, 1 / 6, 1 / 6]])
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
