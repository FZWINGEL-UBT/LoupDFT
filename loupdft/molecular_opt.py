"""Geometry optimisation on the native Gaussian engine (PLAN.md section 16): an ASE calculator (energy and
analytic forces of loupdft.gto_scf.NativeRKS), optimize() as ORCA's "! PBE0 pcSseg-2 Opt", optimize_many() for
sets of molecules (protein fragments, conformers) one after another on the GPU, and optimize_shielding():
opt, then the GIAO shieldings of loupdft.molecular_nmr at the optimised geometry."""

from collections import namedtuple

import numpy as np

HARTREE_EV = 27.211386245988
BOHR_ANG = 0.529177210903

OptResult = namedtuple("OptResult", "symbols positions energy converged steps forces")


def build_mol(symbols, positions, basis="pcSseg-2", charge=0, spin=0):
    """PySCF Mole in Angstrom; basis from PySCF's library, a file (NWChem format), else the Basis Set Exchange
    (as molecular_nmr)."""
    import os

    from pyscf import gto

    def load(el):
        try:
            return gto.basis.load(basis, el)
        except Exception:
            if os.path.isfile(basis):
                return gto.basis.parse(open(basis).read(), el)
            import basis_set_exchange as bse
            return gto.load(bse.get_basis(basis, elements=[el], fmt="nwchem"), el)

    def load_ecp(el):
        try:
            return gto.basis.load_ecp(basis, el)
        except Exception:
            try:
                import basis_set_exchange as bse
                return gto.basis.parse_ecp(bse.get_basis(basis, elements=[el], fmt="nwchem"), el)
            except Exception:
                return []

    els = sorted(set(symbols))
    ecp = {el: e for el in els if (e := load_ecp(el))}
    return gto.M(atom=[(s, tuple(p)) for s, p in zip(symbols, np.asarray(positions, float))],
                 basis={el: load(el) for el in els}, ecp=ecp, charge=charge, spin=spin, unit="Angstrom", verbose=0)


def _ase_calculator_base():
    from ase.calculators.calculator import Calculator
    return Calculator


class NativeCalculator(_ase_calculator_base()):
    """ASE calculator: energy (eV) and forces (eV/A) of NativeRKS or NativeUKS (with optional solvent/embedding).
    Each SCF starts from the previous geometry's converged occupied orbitals, re-orthonormalised in the new
    overlap (same atoms and basis). scf: further NativeRKS/NativeUKS options."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, xc="pbe0", basis="pcSseg-2", auxbasis="def2-universal-jkfit", grid_level=3, charge=0,
                 spin=0, conv_tol=1e-10, conv_tol_grad=1e-6, solvent=None, embedding=None, **scf):
        super().__init__()
        # molecular_nmr.shielding's switches: a coarse first grid, FP32 K / XC until max |[F, D]| < 1e-5 (the last
        # cycles and the gradient in FP64)
        scf.setdefault("coarse_grid_level", max(grid_level - 3, 0) if grid_level > 0 else None)
        scf.setdefault("coarse_switch", 1e-3)
        scf.setdefault("single_switch", 1e-5)
        # The analytic force differentiates only the dense DF functional. Do not let
        # process-wide options or the SCF/NMR auto policy change the energy surface.
        for name, exact in (("fit_method", "dense"), ("k_method", "df")):
            if str(scf.get(name) or "auto").strip().lower() not in ("auto", exact):
                raise NotImplementedError("NativeCalculator requires dense DF without COSX")
            scf[name] = exact
        if scf.get("k_local"):
            raise NotImplementedError("NativeCalculator does not support localized exchange")
        scf["k_local"] = 0.0
        from .gto_mgpu import parse_gpus
        scf["gpus"] = [] if scf.get("gpus") is None else parse_gpus(scf["gpus"])
        if len(scf["gpus"]) > 1 or scf.get("neural_xc_hook") is not None:
            raise NotImplementedError("NativeCalculator requires one GPU and no neural XC hook")
        self.xc, self.basis, self.auxbasis, self.grid_level, self.charge = xc, basis, auxbasis, grid_level, charge
        self.spin = int(spin)
        self.solvent, self.embedding = solvent, embedding
        self.conv_tol, self.conv_tol_grad, self.scf_opts = conv_tol, conv_tol_grad, scf
        self.mf = None
        self.ncalls = 0
        self.history = []  # (energy Eh, max |gradient| Eh/Bohr, SCF cycles, SCF s, gradient s)

    def _guess(self, mol):
        prev = self.mf
        if prev is None or prev.mol.nao != mol.nao or prev.mol.natm != mol.natm:
            return None
        s = mol.intor_symmetric("int1e_ovlp")
        if np.asarray(prev.mo_coeff).ndim == 3:
            dms = []
            for spin in range(2):
                co = prev.mo_coeff[spin][:, prev.mo_occ[spin] > 0]
                if co.shape[1] == 0:
                    dms.append(np.zeros((mol.nao, mol.nao), dtype=float))
                else:
                    w, u = np.linalg.eigh(co.T @ s @ co)
                    co = co @ (u / np.sqrt(w)) @ u.T
                    dms.append(co @ co.T)
            return np.stack(dms)
        co = prev.mo_coeff[:, prev.mo_occ > 0]
        w, u = np.linalg.eigh(co.T @ s @ co)
        co = co @ (u / np.sqrt(w)) @ u.T
        return 2.0 * co @ co.T

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=None):
        import time

        from ase.calculators.calculator import all_changes

        from .gto_scf import NativeRKS, NativeUKS
        super().calculate(atoms, properties, system_changes or all_changes)
        mol = build_mol(self.atoms.get_chemical_symbols(), self.atoms.get_positions(), self.basis, self.charge,
                        spin=self.spin)
        cls = NativeUKS if self.spin != 0 else NativeRKS
        mf = cls(mol, xc=self.xc, auxbasis=self.auxbasis, grid_level=self.grid_level, conv_tol=self.conv_tol,
                 conv_tol_grad=self.conv_tol_grad, solvent=self.solvent, embedding=self.embedding, **self.scf_opts)
        dm0 = self._guess(mol)
        t0 = time.perf_counter()
        mf.kernel(dm0=dm0)
        if not mf.converged:
            raise RuntimeError("SCF did not converge")
        t1 = time.perf_counter()
        g = mf.nuc_grad()
        t2 = time.perf_counter()
        self.mf = mf
        self.ncalls += 1
        self.history.append((mf.e_tot, float(np.abs(g).max()), mf.cycles, t1 - t0, t2 - t1))
        self.results = {"energy": mf.e_tot * HARTREE_EV, "forces": -g * (HARTREE_EV / BOHR_ANG)}


def optimize(symbols, positions, xc="pbe0", basis="pcSseg-2", auxbasis="def2-universal-jkfit", grid_level=3,
             charge=0, spin=0, fmax=0.01, steps=300, optimizer="bfgs", logfile=None, trajectory=None, calc=None,
             solvent=None, embedding=None, **scf):
    """Relax a closed- or open-shell molecule (positions in Angstrom) until every atom's force is below fmax
    (eV/A; ASE's criterion), like ORCA's "! PBE0 pcSseg-2 Opt". optimizer: "bfgs", "lbfgs" or "fire" (ASE).
    Returns OptResult(symbols, positions (A), energy (Eh), converged, steps, forces (eV/A))."""
    from ase import Atoms
    from ase.optimize import BFGS, FIRE, LBFGS
    atoms = Atoms(list(symbols), positions=np.asarray(positions, float))
    atoms.calc = calc or NativeCalculator(xc=xc, basis=basis, auxbasis=auxbasis, grid_level=grid_level,
                                          charge=charge, spin=spin, solvent=solvent, embedding=embedding, **scf)
    opts = {"bfgs": BFGS, "lbfgs": LBFGS, "fire": FIRE}
    if optimizer not in opts:
        raise ValueError(f"optimizer must be one of {', '.join(opts)}")
    opt = opts[optimizer](atoms, logfile=logfile, trajectory=trajectory)
    converged = bool(opt.run(fmax=fmax, steps=steps))
    return OptResult(list(symbols), atoms.get_positions(), atoms.get_potential_energy() / HARTREE_EV, converged,
                     opt.get_number_of_steps(), atoms.get_forces())


def optimize_many(molecules, **kwargs):
    """optimize() for each (symbols, positions) in molecules, one after another on this process's GPU (one per
    process: run several processes, one per GPU or workstation, for larger sets). A molecule that fails gives
    its exception in place of the result."""
    out = []
    for symbols, positions in molecules:
        try:
            out.append(optimize(symbols, positions, **kwargs))
        except Exception as exc:  # keep going through the set
            out.append(exc)
    return out


def optimize_shielding(symbols, positions, xc="pbe0", basis="pcSseg-2", auxbasis="def2-universal-jkfit",
                       grid_level=3, charge=0, spin=0, fmax=0.01, solvent=None, embedding=None,
                       opt_kwargs=None, nmr_kwargs=None):
    """Opt, then NMR at the same level (ORCA: "! PBE0 pcSseg-2 Opt NMR"): returns (OptResult, sigma (natm, 3, 3),
    iso (natm,)) with loupdft.molecular_nmr.shielding(device="native") at the optimised geometry."""
    from .molecular_nmr import shielding
    res = optimize(symbols, positions, xc=xc, basis=basis, auxbasis=auxbasis, grid_level=grid_level,
                   charge=charge, spin=spin, fmax=fmax, solvent=solvent, embedding=embedding, **(opt_kwargs or {}))
    sigma, iso = shielding(symbols, res.positions, xc=xc, basis=basis, auxbasis=auxbasis, grid_level=grid_level,
                           charge=charge, spin=spin, device="native", solvent=solvent, embedding=embedding,
                           **(nmr_kwargs or {}))
    return res, sigma, iso
