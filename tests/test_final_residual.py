"""The converged bands' residual in the Hamiltonian rebuilt at the output state (ScfOptions::final_residual,
src/solvers/scf_check.cu): it falls with the density tolerance, the bands are orthonormal, and computing it
leaves the forces alone."""

import math

import numpy as np
import pytest

from loupdft.system import System

import test_paw
import test_ultrasoft
import util


def cases():
    return {
        "si_pbe": (util.silicon(), dict(ecut=12.0, xc="pbe", kmesh=(2, 2, 2), nbands=8), {}),
        "si2_paw": (test_paw.si2(), dict(ecut=15.0, ecut_rho=60.0, nbands=8, kmesh=(2, 2, 2)), {}),
        "au2_us": (test_ultrasoft.gold_pair(),
                   dict(ecut=12.5, ecut_rho=100.0, nbands=18, smearing="marzari-vanderbilt", kmesh=(1, 2, 2)),
                   dict(smearing_width=0.02, mix_alpha=0.5)),
    }


@pytest.mark.parametrize("name", sorted(cases()))
def test_the_output_residual_follows_the_density_tolerance(name):
    st, build, run = cases()[name]
    last = None
    for rtol in (1e-6, 1e-9):
        with System(**build, **st) as s:
            r = s.scf(scf_etol=1e-12, scf_rtol=rtol, scf_max_iter=200, **run)
            assert r["converged"]
            fr = r["final_residual"]
            # (measured 1 Dec 2026: 1 to 15 times the larger of the density error and the solver's residual)
            assert 0.0 < fr < 40.0 * max(r["rho_err"], r["eig_residual"]), (fr, r["rho_err"], r["eig_residual"])
            # the bands the density is built from are orthonormal (in S's metric with an overlap): the mixed
            # solver's last updates carried S T in single precision, which left ultrasoft Au2 at 1.2e-7 until
            # every solve ended with an exact S-orthonormalisation (1 Dec 2026)
            assert r["final_orthonormality"] < 1e-9, r["final_orthonormality"]
            f_on = s.forces()["forces"]
        if last is not None:
            assert fr < 0.05 * last
        last = fr
    with System(final_residual=0, **build, **st) as s:
        r = s.scf(scf_etol=1e-12, scf_rtol=1e-9, scf_max_iter=200, **run)
        assert math.isnan(r["final_residual"])
        assert np.abs(s.forces()["forces"] - f_on).max() < 1e-12
