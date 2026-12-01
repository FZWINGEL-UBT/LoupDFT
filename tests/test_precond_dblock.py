"""Search directions for metals (ScfOptions::precond_dblock): a smeared cell with d-block atoms takes the
Hamiltonian's diagonal from the first solve on, as precond = 2."""

import numpy as np

from loupdft.system import System

import util


def fe_bcc():
    return dict(cell=5.42 * np.eye(3), species=[util.dojo("Fe")], atom_species=[0, 0],
                frac=np.array([[0, 0, 0], [0.5, 0.5, 0.5]], dtype=float))


def h_applications(precond, **extra):
    build = dict(ecut=30.0, xc="pbe", kmesh=(2, 2, 2), nspin=2, nbands=28, symmetry=True)
    run = {"start_mag:0": 0.6, "scf_max_iter": 60}
    if "smearing" in extra:
        build["smearing"] = extra.pop("smearing")
        run["smearing_width"] = extra.pop("smearing_width")
    with System(**build, **fe_bcc()) as s:
        r = s.scf(precond=precond, **run)
        assert r["converged"]
        return r["h_applications"]


def test_d_block_metal_takes_the_diagonal_from_the_start():
    smear = dict(smearing="marzari-vanderbilt", smearing_width=0.01)
    assert h_applications(1, **smear) == h_applications(2, **smear)
    assert h_applications(1, **smear) != h_applications(0, **smear)
