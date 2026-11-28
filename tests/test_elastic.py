"""Elastic constants from finite differences of the stress (loupdft/elastic.py): the cubic constants from
one composite strain equal those of the full stiffness matrix from six separate strains."""

import numpy as np
import pytest

from loupdft import elastic

import util

SCF = dict(scf_etol=1e-12, scf_rtol=1e-10, scf_max_iter=200)


def test_strain_matrices_use_engineering_shears():
    e = elastic.strain_matrix([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    assert np.allclose(e, e.T) and np.allclose(np.diag(e), [0.1, 0.2, 0.3])
    assert e[1, 2] == 0.2 and e[0, 2] == 0.25 and e[0, 1] == 0.3


@pytest.mark.parametrize("name", ["si_mesh", "lif_gamma"])
def test_cubic_constants_from_one_composite_strain_equal_the_stiffness_matrix(name):
    if name == "si_mesh":
        # a symmetry-reduced mesh: every strained cell reduces its own mesh and starts cold
        st, params = util.silicon(), dict(ecut=8.0, xc="pbe", kmesh=(2, 2, 2), symmetry=True, nbands=8)
    else:
        # Gamma: the strained cells start from the reference cell's wavefunctions
        st, params = util.lif(), dict(ecut=14.0, xc="pbe", nbands=8)
    cub = elastic.cubic(st, params, h=1e-3, **SCF)
    full = elastic.stiffness(st, params, h=1e-3, **SCF)
    c = full["stiffness"]
    assert cub["calculations"] == 2 and full["calculations"] == 12
    scale = abs(c[0, 0])
    assert scale > 1e-4
    # the matrix has the cubic form ...
    assert np.abs(c[[0, 1, 2], [0, 1, 2]] - c[0, 0]).max() < 2e-6 and np.abs(c[[3, 4, 5], [3, 4, 5]] - c[3, 3]).max() < 2e-6
    assert np.abs(c[:3, 3:]).max() < 2e-6 and np.abs(c[3:, :3]).max() < 2e-6 and full["asymmetry"] < 4e-6
    # ... and the composite strain gives its three constants (to the strains' higher orders: 1e-6 relative
    # in silicon, 1e-4 in the one-point rock-salt cell)
    tol = max(2e-6, 3e-4 * scale)
    assert abs(cub["C11"] - c[0, 0]) < tol and abs(cub["C12"] - c[1, 0]) < tol and abs(cub["C44"] - c[3, 3]) < tol
    assert cub["residual"] < 2e-6
    assert abs(cub["C11_GPa"] - cub["C11"] * elastic.GPA) < 1e-9
    if name == "si_mesh":
        assert cub["C11"] > cub["C12"] > 0.0 and cub["C44"] > 0.0  # a stable cubic crystal
