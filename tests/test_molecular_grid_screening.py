"""Whole-label parity for spatially screened grid tiles, including moving-grid forces."""
import numpy as np
import pytest
from ase import Atoms
from ase.units import Bohr
from loupdft.native_molecular import MolecularDFT

@pytest.mark.parametrize("symbols,xyz",[
    ("H2",[[0,0,0],[0,0,1.49]]),
    ("HNCO",[[-2.95,1.75,.08],[-2.30,.04,0],[0,0,0],[2.20,-.02,.06]]),
])
def test_grid_screening(symbols, xyz):
    atoms=Atoms(symbols,positions=np.asarray(xyz)*Bohr)
    results=[]
    for tol in (0.,1e-14):
        atoms.calc=MolecularDFT(exchange="df",integral_tol=1e-12,grid_tol=tol)
        forces=atoms.get_forces()
        results.append((atoms.get_potential_energy(),forces,atoms.calc.iterations))
    a,b=results
    print(symbols,"screen-minus-dense eV",b[0]-a[0],"max eV/A",np.max(np.abs(b[1]-a[1])),flush=True)
    assert abs(b[0]-a[0])<1e-7
    np.testing.assert_allclose(b[1],a[1],rtol=0,atol=2e-6)

