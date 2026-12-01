"""H products replayed from CUDA Graphs (ScfOptions::cuda_graphs, Hamiltonian::set_graphs) give the SCF and the
forces of the ordinary launches: complex k-points, real wavefunctions at Gamma, the paired meta-GGA term, PAW,
an ultrasoft dual grid and the Hubbard projectors."""

import numpy as np
import pytest

from loupdft.system import System

import test_paw
import test_ultrasoft
import util


def cases():
    return {
        "si_pbe_k": (util.silicon(), dict(ecut=12.0, xc="pbe", kmesh=(2, 2, 2), nbands=8), {}),
        "si_gamma_r2scan": (util.silicon(), dict(ecut=12.0, xc="r2scan", nbands=8), {}),
        "lif_r2scan_k": (util.lif(), dict(ecut=18.0, xc="r2scan", kmesh=(2, 2, 2)), {}),
        "lif_u": (util.lif(displace=0.03), dict(ecut=18.0, xc="pbe", kmesh=(2, 2, 2), nbands=10,
                                                **{"hubbard_u:1": 0.2, "hubbard_shell:1": "2P"}), {}),
        "si2_paw": (test_paw.si2(), dict(ecut=15.0, ecut_rho=60.0, nbands=8, kmesh=(2, 2, 2)), {}),
        "au2_us_dual": (test_ultrasoft.gold_pair(),
                        dict(ecut=12.5, ecut_rho=100.0, nbands=18, smearing="marzari-vanderbilt", kmesh=(1, 2, 2)),
                        dict(smearing_width=0.02, mix_alpha=0.5)),
    }


def run(st, build, run_opts, graphs):
    with System(**build, **st) as s:
        r = s.scf(scf_etol=1e-11, scf_rtol=1e-8, scf_max_iter=100, cuda_graphs=graphs, **run_opts)
        assert r["converged"]
        return r, s.forces()["forces"]


@pytest.mark.parametrize("name", sorted(cases()))
def test_graph_replays_match_the_launches(name):
    st, build, run_opts = cases()[name]
    r0, f0 = run(st, build, run_opts, 0)
    r1, f1 = run(st, build, run_opts, 1)
    assert r0["graph_replays"] == 0
    assert r1["graph_replays"] > 0
    # the same kernels in the same order: the same numbers (the step counts agree, so do the energies)
    assert r1["iterations"] == r0["iterations"]
    assert abs(r1["energy"] - r0["energy"]) < 1e-10
    assert np.abs(f1 - f0).max() < 1e-8
