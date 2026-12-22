"""ASE calculator for LoupDFT.

    from loupdft.calculator import LoupDFT
    atoms.calc = LoupDFT(pseudopotentials={"Si": "/path/Si.upf"}, ecut=400.0, kpts=(4, 4, 4), xc="pbe")
    atoms.get_potential_energy(); atoms.get_forces(); atoms.get_stress()

ASE units on the outside (eV, Angstrom), Hartree atomic units inside. With a smearing, ``energy`` and
``free_energy`` are both F = E - TS at fixed charge, or the grand potential F - mu_target N at fixed
electron potential. Forces derive from that same energy.

The calculator keeps its engine system (and with it device memory) between calls:

* When only the positions change (relaxation at a fixed cell, molecular dynamics), the system is kept and the
  SCF starts from the previous wavefunctions and density, the density carried along with the atoms. A new
  cell, other species or parameters, or positions that break a symmetry operation in use build a new
  system and start cold. ``reuse=False`` always starts cold.
* Forces and the stress are computed when they are asked for, from the converged state that is kept: an
  energy costs no derivatives and a force no stress.

``close()`` frees the device memory; a later calculation builds a new system. ``counts`` tells how many
systems were built and how many SCF runs, force and stress evaluations were done.
"""

from __future__ import annotations

import numpy as np
from ase.calculators.calculator import Calculator, PropertyNotImplementedError, all_changes
from ase.units import Bohr, Hartree

from . import electrode, folding
from .system import System, split_params


class LoupDFT(Calculator):
    implemented_properties = ["energy", "free_energy", "forces", "stress", "magmom", "dipole", "charges", "magmoms"]
    discard_results_on_any_change = True  # set(...) of another parameter value invalidates the results

    default_parameters = dict(
        pseudopotentials=None,   # {element symbol: UPF path}
        ecut=None,               # plane-wave cutoff, eV
        kpts=(1, 1, 1),          # Monkhorst-Pack divisions
        kshift=(0, 0, 0),        # 1 shifts the mesh by half a step along that axis
        xc="pbe",
        nbands=0,                # 0: occupied bands plus a margin
        empty_bands=None,        # margin above the majority occupied count, instead of nbands
        fixed_moment=None,       # total N_up - N_down, including all copies when folded
        charge=None,             # cell charge in e (+ removes); None reads atoms.info["charge"], default zero
        countercharge_z=None,    # fractional coordinate of the fixed planar counterelectrode
        solvent_epsilon=None,    # fixed planar dielectric, between the following fractional z coordinates
        solvent_zmin=None,
        solvent_zmax=None,
        target_fermi=None,       # reservoir chemical potential, relative to the selected vacuum, eV
        target_work_function=None,  # alternatively, its negative, eV
        charge_bounds=(-0.1, 0.1),  # lower and upper cell charge for a potential target, e
        potential_tol=1e-4,      # absolute residual, eV
        potential_maxiter=32,    # maximum interior charge trials after the two bracket ends
        spinpol=None,            # None: spin-polarised if any initial magnetic moment is non-zero
        smearing=None,           # None or (name, width in eV), e.g. ("marzari-vanderbilt", 0.2)
        symmetry=True,
        remove_net_force=True,   # subtract the mean force (the grid's egg-box drift)
        d3=False,                # add the D3(BJ) dispersion correction (pbe, r2scan; needs the dftd3 package)
        reuse=True,              # keep the system and its electronic state while only positions change
        adopt_strain=0.005,      # a cell changed by less than this starts from the last cell's state (0: never)
        fold=False,              # a cell that is an exact repeat of a smaller one is calculated as the smaller
                                 # one (loupdft.folding): right when the electronic state repeats as the atoms do
        dipole_correction=False, # Neugebauer-Scheffler / Bengtsson self-consistent z-dipole correction
        dipole_emaxpos="auto",   # sawtooth jump start in [0, 1), or "auto" (center jump in largest vacuum gap)
        dipole_eopreg=0.1,       # fractional width of the sawtooth jump region in (0, 1)
        dipole_eamp=0.0,         # external uniform z electric field, V/Angstrom
        coulomb_truncation="none",  # "none" or "2d" (Sohier-Calandra-Mauri 2017 2D Coulomb cutoff along z)
        scf=None,                # further engine parameters by name, e.g. {"scf_etol": 1e-9}
    )

    def __init__(self, restart=None, label=None, atoms=None, **kwargs):
        self._system = None
        super().__init__(restart=restart, label=label, atoms=atoms, **kwargs)
        self.last = None         # the engine's result dictionary of the last SCF
        self.counts = dict(systems=0, scf=0, restarts=0, forces=0, stress=0)
        self._key = None         # what it was built for (everything but the positions)
        self._disp = None        # dispersion terms of the current geometry
        self._fold = None        # the folding of the current geometry, when it is calculated through its motif
        self._slab_active = False  # whether dipole correction, external field, or 2D truncation was active
        self._planar = None      # cached planar_potential() in atomic units from the last slab SCF
        self._lz_ang = None      # |cell[2]| in Angstrom for planar potential z-axis conversion

    def set(self, **kwargs):
        # Keep mutable input dictionaries independent of the caller: editing and
        # resubmitting the same dict must still trigger ASE's parameter comparison.
        for key in ("scf", "pseudopotentials"):
            if kwargs.get(key) is not None:
                kwargs[key] = dict(kwargs[key])
        return super().set(**kwargs)

    def reset(self):
        super().reset()
        self.close()
        self.last = self._planar = self._disp = self._fold = None

    def check_state(self, atoms, tol=1e-15):
        changes = super().check_state(atoms, tol)
        # ASE's compare_atoms deliberately ignores info. A fractional electron is a real
        # input change, not a displacement to compare to a geometry tolerance.
        if self.atoms is not None and self.parameters.charge is None:
            if not np.array_equal(self.atoms.info.get("charge"), atoms.info.get("charge")):
                changes.append("charge")
        return changes

    def close(self):
        """Free the engine system (device memory). The results stay."""
        if self._system is not None:
            self._system.close()
        self._system = None
        self._key = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ---- the electronic state of the current geometry ----
    def _converge(self, atoms):
        p = self.parameters
        if p.pseudopotentials is None or p.ecut is None:
            raise ValueError("LoupDFT needs pseudopotentials={element: UPF path} and ecut (eV)")

        magmoms = atoms.get_initial_magnetic_moments()
        scf = dict(p.scf or {})
        if "tot_charge" in scf:
            raise ValueError("use charge=... or atoms.info['charge'], not scf['tot_charge']")
        for key in ("empty_bands", "fixed_moment", "countercharge_z", "solvent_epsilon",
                    "solvent_zmin", "solvent_zmax"):
            if p[key] is not None:
                if key in scf:
                    raise ValueError(f"{key} specified both directly and in scf")
                scf[key] = p[key]
        spinpol = bool(p.spinpol)
        if p.spinpol is None:
            spinpol = "fixed_moment" in scf or bool(np.any(np.abs(magmoms) > 1e-8))
        if "fixed_moment" in scf and not spinpol:
            raise ValueError("fixed_moment requires spinpol=True")
        # one engine species per (element, initial moment): atoms meant to differ stay distinguishable
        keys, species, atom_species = [], [], []
        for sym, m in zip(atoms.get_chemical_symbols(), magmoms):
            key = (sym, round(float(m), 6) if spinpol else 0.0)
            if key not in keys:
                keys.append(key)
                species.append(str(p.pseudopotentials[sym]))
            atom_species.append(keys.index(key))

        params = dict(xc=p.xc, nspin=2 if spinpol else 1)
        if p.nbands:
            params["nbands"] = int(p.nbands)
        if p.dipole_correction:
            params["dipole_correction"] = True
        dipole_emaxpos = "auto" if p.dipole_emaxpos is None else p.dipole_emaxpos
        if isinstance(dipole_emaxpos, str):
            dipole_emaxpos = dipole_emaxpos.lower()
        if dipole_emaxpos != "auto":
            params["dipole_emaxpos"] = dipole_emaxpos
        if float(p.dipole_eopreg) != 0.1:
            params["dipole_eopreg"] = float(p.dipole_eopreg)
        if float(p.dipole_eamp) != 0.0:
            params["dipole_eamp"] = float(p.dipole_eamp) * Bohr / Hartree  # V/Angstrom -> Ha/Bohr
        coulomb_trunc = "none" if p.coulomb_truncation is None else str(p.coulomb_truncation).lower()
        if coulomb_trunc != "none":
            params["coulomb_truncation"] = coulomb_trunc

        if p.smearing is not None:
            scf["smearing"] = p.smearing[0]
            scf["smearing_width"] = float(p.smearing[1]) / Hartree
        elif spinpol and "smearing" not in scf:
            raise ValueError("spin-polarised calculations need a smearing")
        # what shapes the system (Hubbard shells, precision, slab electrostatics, the smearing that sets the
        # number of bands) must be there when it is built: passed to scf() it would be refused
        build, scf = split_params(scf)
        params.update(build)
        charge = atoms.info.get("charge") if p.charge is None else p.charge
        target = electrode.target_mu(p, params, scf, charge)
        if charge is not None:
            params["tot_charge"] = electrode.finite(charge, "charge")

        pbc = tuple(bool(x) for x in atoms.pbc)
        coulomb_2d = str(params.get("coulomb_truncation", "none") or "none").lower() == "2d"
        if pbc == (True, True, True):
            pass
        elif coulomb_2d and pbc == (True, True, False):
            if np.linalg.norm(np.asarray(atoms.cell, dtype=float)[2]) <= 1e-12:
                raise ValueError("coulomb_truncation='2d' with pbc=(True, True, False) requires a non-zero cell[2]")
        else:
            if coulomb_2d:
                raise ValueError("coulomb_truncation='2d' requires pbc=(True, True, True) or (True, True, False)")
            raise ValueError("LoupDFT is a periodic code: set pbc=True (use vacuum for molecules and slabs)")

        slab_active = (
            bool(params.get("dipole_correction", False))
            or abs(float(params.get("dipole_eamp", 0.0))) > 0.0
            or coulomb_2d
            or "countercharge_z" in params
            or params.get("solvent_epsilon", 1) != 1
        )

        cell = np.asarray(atoms.cell, dtype=float) / Bohr
        frac = atoms.get_scaled_positions(wrap=False)
        kmesh, kshift = tuple(int(k) for k in p.kpts), tuple(int(k) for k in p.kshift)
        mesh = dict(kmesh=kmesh, kshift=kshift, symmetry=bool(p.symmetry))
        fold = None
        if p.fold:
            fold = folding.find(
                dict(cell=cell, species=species, atom_species=np.array(atom_species), frac=frac),
                in_plane_only=slab_active,
            )
        if fold is not None:
            # the motif at the folded k-points; species (element, moment) repeat with the atoms
            kpts, weights = fold.kpoints(kmesh=kmesh, kshift=kshift)
            mesh = dict(kpts=kpts, weights=weights)
            cell, frac = fold.motif["cell"], fold.motif["frac"]
            atom_species = [int(a) for a in fold.motif["atom_species"]]
            folding.motif_parameters(params, fold.copies)
        copies = 1 if fold is None else fold.copies
        geometry = dict(cell=cell, species=species, atom_species=atom_species, frac=frac,
                        ecut=float(p.ecut) / Hartree, **mesh)
        shape = (cell.tobytes(), tuple(species), tuple(atom_species), tuple(keys), float(p.ecut),
                 kmesh, kshift, bool(p.symmetry),
                 None if fold is None else (fold.supercell_matrix.tobytes(), fold.atom_map.tobytes()))
        if target is None:
            key = (*shape, tuple(sorted((k, repr(v)) for k, v in params.items())))
            res = self._run_scf(geometry, params, scf, keys, spinpol, key)
        else:
            def trial(q):
                self.close()  # never duplicate the live orbital workspace, even across a cell change
                params["tot_charge"] = q / copies
                result = self._run_scf(geometry, params, scf, keys, spinpol, None)
                # The first endpoint has the most electrons. Keep its variational space
                # fixed across the solve instead of jumping by a band at integer filling.
                params.pop("empty_bands", None)
                params["nbands"] = result["eigenvalues"].shape[1]
                return result

            res = electrode.solve_charge(trial, target, p.charge_bounds, p.potential_tol, p.potential_maxiter)
        res["copies"] = copies
        if fold is not None:
            for ext in ("energy", "e_band", "e_one", "e_hartree", "e_xc", "e_local", "e_ewald",
                        "e_hubbard", "e_dipole", "e_countercharge", "e_solvation", "smearing_term",
                        "magnetization", "abs_magnetization", "dipole", "dipole_el", "dipole_ion", "dipole_countercharge",
                        "dipole_jump_charge", "nelec", "tot_charge", "e_paw", "e_paw_hartree_ae",
                        "e_paw_hartree_ps", "e_paw_xc_ae", "e_paw_xc_ps"):
                res[ext] *= copies
        self._fold = fold
        self._slab_active = slab_active
        self._field = params.get("dipole_eamp", 0.0)
        self._fixed_source = folding.planar_source(params)
        # Compare actual physical inputs, not launch details, SCF tolerances or field
        # amplitude. A bare external field has a jump but its zero-field reference does not.
        jump = None
        if params.get("dipole_correction"):
            jump = (res["dipole_emaxpos"], params.get("dipole_eopreg", 0.1))
        hubbard = tuple((params.get(f"hubbard_u:{i}", 0.0), params.get(f"hubbard_shell:{i}", "").upper())
                        for i in range(len(species)))
        self._profile_key = (
            shape, self._system.fft_dims, self._system.get_d("ecut_rho"), res["eigenvalues"].shape[1],
            jump, coulomb_2d, res["countercharge_z"] if res["countercharge_side"] else None,
            params.get("solvent_epsilon", 1), params.get("solvent_zmin"), params.get("solvent_zmax"),
            params["nspin"], params.get("fixed_moment"), params["xc"], params.get("smearing", "none"),
            scf.get("smearing_width", 0.0), hubbard, params.get("hubbard_projectors", "atomic"),
            params.get("mgga_core_tau", 1), params.get("mgga_alpha_reg", -1), scf.get("mgga_vtau_floor", -0.9),
            params.get("rs_projectors", 0.0), params.get("rs_mask", 2.0), params.get("dual_grid", 1),
        )
        self._lz_ang = float(np.linalg.norm(np.asarray(atoms.cell, dtype=float)[2]))
        self._planar = self._system.planar_potential() if slab_active else None
        self.last = res
        self._disp = None
        return target

    def _run_scf(self, geometry, params, scf, keys, spinpol, key):
        p = self.parameters
        cell, frac = geometry["cell"], geometry["frac"]

        s = None
        if p.reuse and self._system is not None and self._key == key:
            try:
                self._system.set_positions(frac)
                s = self._system
            except RuntimeError:
                s = None  # positions break a symmetry operation or enter the dipole jump region: a new system
        if s is None:
            # a small change of the cell (a step of a cell relaxation): the new system starts from the old
            # one's converged state, for which both are alive for a moment; anything else starts cold
            old = None
            if (p.reuse and p.adopt_strain > 0 and self._system is not None and self._key is not None
                    and self._key[1:] == key[1:]):
                strain = cell @ np.linalg.inv(np.frombuffer(self._key[0]).reshape(3, 3)) - np.eye(3)
                if np.abs(strain).max() < p.adopt_strain:
                    old = self._system
            make = lambda: System(**geometry, **params)
            if old is not None:
                try:
                    s = make()
                    s.adopt(old)
                    self.counts["adoptions"] = self.counts.get("adoptions", 0) + 1
                except (RuntimeError, MemoryError):
                    # no room for two systems, or states that do not fit: a cold start
                    if s is not None:
                        s.close()
                    s = None
            self.close()
            if s is None:
                s = make()
            self._system, self._key = s, key
            self.counts["systems"] += 1
            if spinpol:
                for i, (sym, m) in enumerate(keys):
                    zval = s.get_d(f"zval:{i}")
                    scf[f"start_mag:{i}"] = float(np.clip(m / zval, -1.0, 1.0))
        res = s.scf(**scf)
        self.counts["scf"] += 1
        self.counts["restarts"] += int(res["restarted"])
        if not res["converged"] and not res["xl_accepted"]:
            self.close()
            gap = res.get("gap", float("nan"))
            hint = (f"; the gap between occupied and empty bands is {gap * 27.211386245988:.3f} eV: use a smearing"
                    if gap < 0.1 / 27.211386245988 else "")
            raise RuntimeError(f"SCF did not converge in {res['iterations']} iterations "
                               f"(density error {res['rho_err']:.2e}){hint}")
        res["nk"] = s.nk
        res["nsym"] = s.get_i("nsym")
        return res

    def get_fermi_level(self) -> float:
        """Fermi level of the last converged calculation in eV."""
        if self.last is None:
            raise RuntimeError("no converged calculation available; run an energy calculation first")
        return float(self.last["fermi"]) * Hartree

    def get_vacuum_levels(self) -> tuple[float, float]:
        """Lower and upper vacuum electrostatic potential levels ``(v_vac_low, v_vac_high)`` in eV.

        Returns ``(nan, nan)`` when slab electrostatics is inactive or a nonzero external field
        ``dipole_eamp`` slopes the vacuum potential.
        """
        if self.last is None:
            raise RuntimeError("no converged calculation available; run an energy calculation first")
        return (
            float(self.last["v_vac_low"]) * Hartree,
            float(self.last["v_vac_high"]) * Hartree,
        )

    def get_work_functions(self) -> tuple[float, float]:
        """Lower and upper surface work functions ``(work_function_low, work_function_high)`` in eV.

        Defined as ``V_vac - E_F`` using the purely electrostatic planar potential (excluding ``v_xc``).
        Returns ``(nan, nan)`` when undefined or inactive.
        """
        if self.last is None:
            raise RuntimeError("no converged calculation available; run an energy calculation first")
        return (
            float(self.last["work_function_low"]) * Hartree,
            float(self.last["work_function_high"]) * Hartree,
        )

    def get_planar_potential(self) -> dict:
        """Planar-averaged electrostatic potential and charge density along z in ASE units.

        Returns:
            Dictionary with 1D ``float64`` arrays of length ``n3``:
            - ``"z"``: z grid coordinates in Angstrom (``[0, L_z)``).
            - ``"v_elstat"``: planar-averaged electrostatic potential ``V_loc + V_H + V_saw`` in eV
              (excluding ``v_xc``).
            - ``"rho"``: planar-averaged total electron density in e/Angstrom^3.
        """
        if self.last is None:
            raise RuntimeError("no converged calculation available; run an energy calculation first")
        if self._planar is not None:
            raw = self._planar
        elif self._system is not None:
            raw = self._system.planar_potential()
        else:
            raise RuntimeError("planar potential is not available for this calculation")
        lz_ang = self._lz_ang
        if lz_ang is None:
            lz_ang = float(np.linalg.norm(np.asarray(self.atoms.cell, dtype=float)[2]))
        return {
            "z": raw["z"] * lz_ang,
            "v_elstat": raw["v_elstat"] * Hartree,
            "rho": raw["rho"] / (Bohr ** 3),
        }

    def get_induced_charge(self, zero_field, zmin, zmax) -> float:
        """Signed induced charge (e) between zmin and zmax (Å) relative to a zero-field calculator.

        The cell, atoms, positions, total charge, electrostatic boundary and FFT grid must agree.
        Positive means electron depletion. Integrates the periodic linear interpolant of minus
        the planar electron-density change, not the electron count in the sawtooth turnaround.
        """
        if not (self.last and self.last["converged"] and zero_field.last and zero_field.last["converged"]):
            raise RuntimeError("no converged calculation available for both field and reference")
        if not self._field or zero_field._field:
            raise ValueError("compare a nonzero field to a zero-field reference")
        a, b = self.atoms, zero_field.atoms
        if (not np.array_equal(a.numbers, b.numbers) or not np.array_equal(a.pbc, b.pbc)
                or not np.array_equal(a.cell, b.cell) or not np.array_equal(a.positions, b.positions)):
            raise ValueError("field and reference need identical geometry")
        if (self._profile_key != zero_field._profile_key or self.last["tot_charge"] != zero_field.last["tot_charge"]
                or not np.array_equal(a.get_initial_magnetic_moments(), b.get_initial_magnetic_moments())):
            raise ValueError("field and reference need the same electronic setup, grid, slab boundary and charge")

        def density(calc):
            if calc._planar is not None:
                return calc._planar["rho"]
            if calc._system is None:
                raise RuntimeError("planar density unavailable after closing a non-slab calculation")
            return calc._system.array("rho_planar", np.float64, calc._system.fft_dims[2])

        return electrode.induced_charge(density(self), density(zero_field), a.cell.area(2),
                                        self._lz_ang, zmin, zmax) / Bohr**3

    def _dispersion(self, atoms, gradients=True):
        if self._disp is None or (gradients and "forces" not in self._disp):
            from .dispersion import d3
            self._disp = d3(np.asarray(atoms.cell) / Bohr, atoms.get_atomic_numbers(),
                            atoms.get_scaled_positions(wrap=False), self.parameters.xc, gradients=gradients)
        return self._disp

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        p = self.parameters
        atoms = self.atoms
        if system_changes or self._system is None or self.last is None or "energy" not in self.results:
            self.results = {}
            self.last = self._planar = None
            try:
                target = self._converge(atoms)
            finally:
                if self.last is None:
                    self.close()  # a failed trial is neither a result nor a valid restart
            energy = self.last["energy"]
            if p.d3:
                need_derivatives = "forces" in properties or "stress" in properties
                self.last["e_dispersion"] = self._dispersion(atoms, need_derivatives)["energy"]
                energy = energy + self.last["e_dispersion"]
            energy *= Hartree
            charge = self.last["tot_charge"]
            nelec = self.last["nelec"]
            self.results.update(helmholtz_free_energy=energy, nelec=nelec, charge=charge,
                                charge_per_area=charge / atoms.cell.area(2), magmom=self.last["magnetization"])
            if self.last["countercharge_side"]:
                mu = self.last["electron_mu"] * Hartree
                self.results.update(electron_mu=mu, work_function=-mu)
            if target is not None:
                # The reservoir potential, not the cell-gauge Fermi level, is fixed.
                # Stationarity in N cancels the implicit dN/dR in d(F - mu_target N)/dR.
                energy -= target * nelec
                self.results["grand_potential"] = energy
            self.results.update(energy=energy, free_energy=energy)
            if self._slab_active:
                dip_z = self.last.get("dipole", float("nan"))
                if np.isfinite(dip_z):
                    self.results["dipole"] = np.array([0.0, 0.0, float(dip_z) * Bohr], dtype=np.float64)
        if "dipole" in properties and "dipole" not in self.results:
            raise PropertyNotImplementedError(
                "dipole requires dipole_correction=True, dipole_eamp != 0, or coulomb_truncation='2d'"
            )
        s = self._system
        if "stress" in properties and self._fixed_source:
            raise PropertyNotImplementedError("no stress with cell charge, a fixed counterelectrode or dielectric")
        if ("charges" in properties or "magmoms" in properties) and "charges" not in self.results:
            labels = s.hirshfeld()
            if self._fold is not None:
                labels = labels[self._fold.atom_map]
            self.results["charges"], self.results["magmoms"] = labels.T
        # asked for together, forces and stress come from one request that shares their common terms
        missing = {q for q in ("forces", "stress") if q in properties and q not in self.results}
        both = s.forces_and_stress() if len(missing) == 2 else None
        if "forces" in properties and "forces" not in self.results:
            forces = (both if both is not None else s.forces())["forces"].copy()
            if self._fold is not None:
                forces = forces[self._fold.atom_map]
            self.counts["forces"] += 1
            if p.remove_net_force and not self._fixed_source and not self._field:
                forces -= forces.mean(axis=0)
            if p.d3:
                forces = forces + self._dispersion(atoms)["forces"]
            self.results["forces"] = forces * Hartree / Bohr
        if "stress" in properties and "stress" not in self.results:
            stress = (both if both is not None else s.stress())["stress"]
            self.counts["stress"] += 1
            if p.d3:
                stress = stress + self._dispersion(atoms)["stress"]
            sig = -stress * Hartree / Bohr ** 3  # ASE: (1/V) dE/d eps
            self.results["stress"] = np.array([sig[0, 0], sig[1, 1], sig[2, 2], sig[1, 2], sig[0, 2], sig[0, 1]])
