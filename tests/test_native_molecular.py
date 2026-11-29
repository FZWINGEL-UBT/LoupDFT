"""Whole-label regression for the native molecular calculator."""
import numpy as np
from ase import Atoms
from ase.units import Bohr, Hartree
from loupdft.native_molecular import MolecularDFT


def test_h2_hybrid_label():
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.49*Bohr]])
    atoms.calc = MolecularDFT()
    forces = atoms.get_forces()
    assert abs(atoms.get_potential_energy()/Hartree + 1.1690693078032723) < 2e-7
    np.testing.assert_allclose(forces.sum(axis=0), 0, atol=1e-6)
    assert abs(forces[1, 2]*Bohr/Hartree + .02948402) < 2e-6
    energies = []
    for sign in (-1, 1):
        atoms.positions[1, 2] = (1.49 + sign*1e-4)*Bohr
        energies.append(atoms.get_potential_energy())
    assert abs(forces[1, 2] + (energies[1]-energies[0])/(2e-4*Bohr)) < 2e-5
