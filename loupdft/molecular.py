"""Isolated, closed-shell CHNO labels with the N3tBu range-separated hybrid."""
import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.units import Hartree, Bohr


class MolecularDFT(Calculator):
    """ωB97M-D3BJ/def2-TZVPPD. Optional dependencies: PySCF, dftd3, GPU4PySCF."""
    implemented_properties = ["energy", "forces"]
    default_parameters = dict(device="gpu", charge=0, grid_level=4, conv_tol=1e-9, verbose=0,
                              exchange="density_fit")

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        from pyscf import gto, dft
        from dftd3.interface import DispersionModel, RationalDampingParam
        atoms = self.atoms
        if atoms.pbc.any() or not set(atoms.numbers) <= {1, 6, 7, 8} or any(atoms.get_initial_magnetic_moments()):
            raise ValueError("MolecularDFT requires an isolated closed-shell CHNO cluster")
        mol = gto.M(atom=list(zip(atoms.get_chemical_symbols(), atoms.positions)),
                    basis="def2-tzvppd", charge=self.parameters.charge, spin=0,
                    unit="Angstrom", verbose=self.parameters.verbose)
        mf = dft.RKS(mol)
        if self.parameters.exchange == "density_fit":
            mf = mf.density_fit(auxbasis="def2-universal-jkfit")
        elif self.parameters.exchange != "direct":
            raise ValueError("exchange must be direct or density_fit")
        mf.xc = "wb97m_v"
        mf.nlc = 0
        mf.grids.level = self.parameters.grid_level
        mf.conv_tol = self.parameters.conv_tol
        if self.parameters.device == "gpu":
            mf = mf.to_gpu()
        elif self.parameters.device != "cpu":
            raise ValueError("device must be cpu or gpu")
        if mf.do_nlc():
            raise RuntimeError("VV10 must be disabled for the D3BJ variant")
        energy = mf.kernel()
        if not mf.converged:
            raise RuntimeError("Molecular SCF failed to converge")
        model = DispersionModel(atoms.numbers, mol.atom_coords())
        param = RationalDampingParam(s6=1., s8=.3908, a1=.566, a2=3.128, s9=0.)
        forces = "forces" in properties
        disp = model.get_dispersion(param, grad=forces)
        result = {"energy": float(energy + disp["energy"])*Hartree}
        if forces:
            grad = mf.nuc_grad_method()
            grad.grid_response = True
            electronic = grad.kernel()
            if hasattr(electronic, "get"):
                electronic = electronic.get()
            result["forces"] = -np.asarray(electronic + disp["gradient"]) * (Hartree / Bohr)
        self.results = result
