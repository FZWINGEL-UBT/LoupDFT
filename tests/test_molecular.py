"""Regression for the isolated-cluster hybrid calculator (optional PySCF dependencies)."""
import numpy as np
import pytest
from ase import Atoms

from loupdft.molecular import MolecularDFT


@pytest.mark.parametrize("exchange", ["density_fit", "direct"])
def test_molecular_gradient(exchange):
    pytest.importorskip("pyscf")
    pytest.importorskip("dftd3")
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, .79]])
    atoms.calc = MolecularDFT(device="cpu", exchange=exchange)
    force = atoms.get_forces()[1, 2]
    e = []
    for z in (.7899, .7901):
        atoms.positions[1, 2] = z
        e.append(atoms.get_potential_energy())
    assert abs(force + (e[1] - e[0])/.0002) < 2e-4
    assert np.isfinite(force)
