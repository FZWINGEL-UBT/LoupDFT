"""The functional evaluated once per orbit of grid points (XcGrid::set_orbits, xc_orbits = 1) gives the SCF,
forces and stress of the evaluation at every point: GGA and r2SCAN, spin, a dense PAW grid."""

import numpy as np
import pytest

from loupdft.system import System

import util


def iron_bcc(a=5.42):
    return dict(cell=a * np.eye(3), species=[util.dojo("Fe")], atom_species=[0, 0],
                frac=np.array([[0, 0, 0], [0.5, 0.5, 0.5]], dtype=float))


def cases():
    return {
        "si_pbe": (util.silicon(), dict(ecut=15.0, xc="pbe", kmesh=(3, 3, 3)), {}),
        "si_r2scan": (util.silicon(), dict(ecut=15.0, xc="r2scan", kmesh=(3, 3, 3)), {}),
        "lif_r2scan": (util.lif(), dict(ecut=18.0, xc="r2scan", kmesh=(2, 2, 2)), {}),
        "fe_spin_r2scan": (iron_bcc(), dict(ecut=30.0, xc="r2scan", kmesh=(3, 3, 3), nspin=2, nbands=28,
                                            smearing="marzari-vanderbilt"),
                           {"smearing_width": 0.01, "start_mag:0": 0.6}),
        "si_paw_r2scan": ({**util.silicon(), "species": [util.jth("Si")]},
                          dict(ecut=15.0, ecut_rho=60.0, xc="r2scan", nbands=8, kmesh=(2, 2, 2)), {}),
    }


def run(st, build, run_opts, orbits):
    with System(**build, symmetry=True, xc_orbits=orbits, **st) as s:
        r = s.scf(scf_etol=1e-12, scf_rtol=1e-10, scf_max_iter=200, **run_opts)
        assert r["converged"]
        fs = s.forces_and_stress()
        return r, fs, s.get_i("xc_orbits"), None


@pytest.mark.parametrize("name", sorted(cases()))
def test_orbit_evaluation_matches_every_point(name):
    st, build, run_opts = cases()[name]
    r0, fs0, n0, _ = run(st, build, run_opts, 0)
    r1, fs1, n1, _ = run(st, build, run_opts, 1)
    assert n0 == 0 and n1 > 0
    assert abs(r1["energy"] - r0["energy"]) < 1e-10, (r1["energy"], r0["energy"])
    assert np.abs(fs1["forces"] - fs0["forces"]).max() < 1e-8
    assert np.abs(np.asarray(fs1["stress"]) - np.asarray(fs0["stress"])).max() < 1e-9
