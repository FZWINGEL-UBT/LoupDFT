"""Native all-electron ωB97M-D3BJ/def2-TZVPPD for closed-shell isolated CHNO."""
import ctypes as ct
import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.units import Bohr, Hartree
from ._lib import lib, LoupDFTError


class MolecularDFT(Calculator):
    """Native CUDA Gaussian calculator. Positions and results follow ASE units."""
    implemented_properties = ["energy", "forces"]
    default_parameters = dict(charge=0, radial_order=75, integral_tol=1e-14, exchange="direct", grid_tol=0.0, initial_occupied=None)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        atoms = self.atoms
        if atoms.pbc.any() or not set(atoms.numbers) <= {1, 6, 7, 8} or any(atoms.get_initial_magnetic_moments()):
            raise ValueError("MolecularDFT requires an isolated closed-shell CHNO cluster")
        charge = self.parameters.charge
        nr = self.parameters.radial_order
        if int(charge) != charge or int(nr) != nr:
            raise ValueError("charge and radial_order must be integers")
        for key in self.parameters:
            if key not in self.default_parameters:
                raise ValueError(f"Unknown native molecular option: {key}")
        z = np.ascontiguousarray(atoms.numbers, dtype=np.int32)
        pos = np.ascontiguousarray(atoms.positions / Bohr, dtype=np.float64)
        force = np.empty_like(pos) if "forces" in properties else None
        energy = ct.c_double()
        iterations = ct.c_int()
        error = ct.create_string_buffer(2048)
        mode = self.parameters.exchange
        if mode not in ("direct", "df"):
            raise ValueError("exchange must be 'direct' or 'df'")
        grid_tol = float(self.parameters.grid_tol)
        if not np.isfinite(grid_tol) or grid_tol < 0 or (grid_tol and mode != "df"):
            raise ValueError("grid_tol must be finite, nonnegative, and zero for direct exchange")
        extra = [grid_tol] if grid_tol else []
        extra_types = [ct.c_double] if grid_tol else []
        if self.parameters.initial_occupied is not None:
            seed = np.ascontiguousarray(self.parameters.initial_occupied, dtype=np.float64)
            if mode != "df" or seed.ndim != 2 or not seed.size or not np.isfinite(seed).all():
                raise ValueError("initial_occupied requires DF exchange and a finite nocc by nsph matrix")
            extra = [grid_tol, seed.ctypes.data, *seed.shape]
            extra_types = [ct.c_double, ct.c_void_p, ct.c_int, ct.c_int]
            func = lib().ldft_molecular_seeded_df_label
        elif grid_tol:
            func = lib().ldft_molecular_screened_df_label
        else:
            func = lib().ldft_molecular_df_label if mode == "df" else lib().ldft_molecular_label
        func.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int,
                         ct.c_double, *extra_types, ct.POINTER(ct.c_double), ct.c_void_p, ct.POINTER(ct.c_int),
                         ct.c_char_p, ct.c_size_t]
        status = func(len(z), z.ctypes.data, pos.ctypes.data, int(charge), int(nr), float(self.parameters.integral_tol), *extra, ct.byref(energy),
                      force.ctypes.data if force is not None else None, ct.byref(iterations), error, len(error))
        if status:
            raise LoupDFTError(error.value.decode())
        self.iterations = iterations.value
        self.results = {"energy": energy.value * Hartree}
        if force is not None:
            self.results["forces"] = force * (Hartree / Bohr)
