"""Small projected eigen- and Cholesky problems on a host LAPACK (host_eig: the largest order, 0 = never;
the library is the OpenBLAS of the SciPy or NumPy wheel). Only who solves the small matrices changes: the
calculations agree with the GPU path, real and complex, single and double precision, one or several
channels."""

import numpy as np
import pytest

from loupdft import _lib
from loupdft.system import System

import util

TIGHT = dict(scf_etol=1e-11, scf_rtol=1e-9, eig_tol_floor=1e-10)
DEFAULT_ORDER = 192

pytestmark = pytest.mark.skipif(not _lib.bundled_lapack(), reason="no OpenBLAS in the SciPy or NumPy wheel")


@pytest.fixture(autouse=True)
def restore():
    # host_eig and the library are switches of the process: set them back whatever happens
    yield
    _lib.set_host_lapack("")
    with System(ecut=5.0, cell=6.0 * np.eye(3), species=[util.upf("Li")], atom_species=[0], frac=np.zeros((1, 3))) as s:
        s.set(host_eig=DEFAULT_ORDER, host_eig_batch=8, host_eig_threads=1)


def cases():
    box = 12.0
    o2 = dict(cell=box * np.eye(3), species=[util.upf("O")], atom_species=[0, 0],
              frac=(np.array([[0, 0, -1.14], [0, 0, 1.14]]) + box / 2) / box)
    li2 = dict(cell=6.5 * np.eye(3), species=[util.upf("Li")], atom_species=[0, 0],
               frac=np.array([[0.0, 0.0, 0.0], [0.52, 0.49, 0.5]]))
    kpts, weights = util.monkhorst_pack(2, 2, 2, shift=(0.5, 0.5, 0.5))
    return {
        "si8_real_gamma_mixed": (util.silicon(displace=0.05), dict(ecut=10.0, xc="r2scan")),
        "sio_double": (util.triclinic_sio(), dict(ecut=12.0, xc="pbe", nbands=12, precision="double")),
        "lif_kpoints_complex": (util.lif(displace=0.03), dict(ecut=18.0, xc="r2scan", nbands=9, kpts=kpts,
                                                              weights=weights)),
        "li2_metal": (li2, dict(ecut=14.0, xc="pbe", smearing="marzari-vanderbilt", smearing_width=0.02)),
        "o2_spin": (o2, dict(ecut=22.0, xc="pbe", nspin=2, smearing="gaussian", nbands=10,
                             **{"smearing_width": 0.005, "start_mag:0": 0.5})),
    }


def run(st, order, **kw):
    scf = {k: kw.pop(k) for k in list(kw) if k in ("smearing_width", "start_mag:0")}
    with System(profile=1, **kw, **st) as s:
        r = s.scf(host_eig=order, **TIGHT, **scf)
        assert r["converged"]
        return r, s.forces_and_stress(), s.profile()


def test_the_wheels_openblas_is_opened():
    assert _lib.host_lapack() == _lib.bundled_lapack()
    _lib.set_host_lapack("none")
    assert _lib.host_lapack() == ""
    _lib.set_host_lapack("/nonexistent/liblapack.so")
    assert _lib.host_lapack() == ""
    _lib.set_host_lapack("")
    assert _lib.host_lapack() == _lib.bundled_lapack()


@pytest.mark.parametrize("name", sorted(cases()))
def test_host_and_device_solves_give_the_same_calculation(name):
    st, kw = cases()[name]
    r0, f0, p0 = run(st, 0, **dict(kw))
    r, f, p = run(st, DEFAULT_ORDER, **dict(kw))
    assert "host LAPACK" not in p0
    assert "host LAPACK eigensolver" in p and "host LAPACK Cholesky" in p, p
    assert abs(r["energy"] - r0["energy"]) < 5e-9, r["energy"] - r0["energy"]
    assert np.abs(f["forces"] - f0["forces"]).max() < 5e-7
    assert np.abs(f["stress"] - f0["stress"]).max() < 5e-8
    assert abs(r["iterations"] - r0["iterations"]) <= 2, (r["iterations"], r0["iterations"])


def test_without_a_library_the_gpu_solves_everything():
    st, kw = cases()["si8_real_gamma_mixed"]
    _lib.set_host_lapack("none")
    r, f, p = run(st, DEFAULT_ORDER, **dict(kw))
    assert "host LAPACK" not in p
    _lib.set_host_lapack("")
    r1, f1, p1 = run(st, DEFAULT_ORDER, **dict(kw))
    assert "host LAPACK" in p1
    assert abs(r["energy"] - r1["energy"]) < 5e-9


def test_a_large_problem_stays_on_the_gpu():
    st, kw = cases()["si8_real_gamma_mixed"]
    r, f, p = run(st, 3, **dict(kw))  # every projected matrix has at least 4 rows (search blocks too)
    assert "host LAPACK" not in p
