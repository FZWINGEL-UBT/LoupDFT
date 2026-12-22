# Workflows & ASE

On top of `loupdft.system.System` and the molecular GTO engine, LoupDFT ships plane-wave and molecular ASE calculators (`LoupDFT`, `NativeCalculator`) and pure-Python modules for dispersion, phonons, elastic constants, supercell k-point folding, concurrent multi-cell GPU labeling, QM/MACE explicit-solvent workflows (`loupdft.qmml`), operator-level diagnostic hooks, and Quantum ESPRESSO oracle verification.

## Plane-wave ASE calculator (`loupdft.calculator.LoupDFT`)

[`loupdft.calculator.LoupDFT`](../reference/api.md) implements ASE's `Calculator` interface with properties `energy`, `free_energy`, `forces`, `stress`, `magmom`, `dipole`, `charges` and `magmoms`.

```python
from ase.build import bulk
from loupdft.calculator import LoupDFT

atoms = bulk("Si", "diamond", a=5.43)
atoms.calc = LoupDFT(
    pseudopotentials={"Si": "Si_ONCV_PBE-1.1.upf"},
    ecut=400.0,              # eV
    kpts=(4, 4, 4),
    xc="r2scan",
    d3=True,                 # add Grimme D3(BJ) via simple-dftd3
)

print("Energy (eV):   ", atoms.get_potential_energy())
print("Forces (eV/A): ", atoms.get_forces())
print("Stress (eV/A^3):", atoms.get_stress())
print("Counts:        ", atoms.calc.counts)
atoms.calc.close()           # release GPU arena explicitly when finished
```

### Units and conventions

- **External ASE units:** Energies in eV (`energy` and `free_energy` both report $F = E - TS$ at fixed charge or $\Omega=F-\mu_\text{target}N$ at fixed potential), lengths in Å, forces in eV/Å, stress in ASE's tensile-positive 6-component Voigt order `[xx, yy, zz, yz, xz, xy]` in $\text{eV/Å}^3$ ($\sigma_{\text{ASE}} = -\sigma_{\text{engine}} \cdot \text{Ha}/\text{Bohr}^3$), and dipole moment in $e\cdot\text{Å}$.
- **Periodic boundary conditions:** `atoms.pbc` must be `(True, True, True)` in general (place molecules and slabs in a periodic box with vacuum). When `coulomb_truncation="2d"` is set, `pbc=(True, True, False)` is also accepted provided `cell[2]` is non-zero.
- **Lazy, shared derivatives:** Requesting only `energy` computes neither forces nor stress; requesting `forces` computes no stress; requesting both `forces` and `stress` in one `calculate` call invokes `System.forces_and_stress()`, sharing common terms.
- **State reuse and cell adoption:** By default (`reuse=True`), fixed-cell moves call `System.set_positions()` for warm restarts, and small cell changes below `adopt_strain=0.005` (0.5%) call `System.adopt()` automatically (falling back cleanly to a cold start if memory or compatibility prevents adoption). Breaking a symmetry operation in use or entering the dipole jump region triggers a fresh `System`.
- **Spin polarization:** If `spinpol=None` (default), `nspin=2` is enabled automatically when `fixed_moment` is specified (including zero) or any initial magnetic moment exceeds `1e-8` in magnitude. Distinct `(element, initial_moment)` pairs become distinct engine species so antiferromagnetic sublattices remain distinguishable under symmetry. Supply a `smearing` tuple for a spin-polarized calculation.
- **Inspection & cleanup:** `calc.last` holds the engine's last SCF result dictionary (in Hartree atomic units, scaled by `copies` for extensive quantities when folded); `calc.counts` tracks `systems`, `scf`, `restarts`, `adoptions` (present once an adoption occurs), `forces`, and `stress`; `calc.close()` releases device memory while keeping `calc.results`.

### Calculator parameters

| Parameter | Default | Description |
| --- | --- | --- |
| `pseudopotentials` | `None` *(required)* | `{element_symbol: upf_path}` mapping |
| `ecut` | `None` *(required)* | Plane-wave kinetic energy cutoff in **eV** |
| `kpts` | `(1, 1, 1)` | Monkhorst–Pack mesh divisions `(n1, n2, n3)` |
| `kshift` | `(0, 0, 0)` | Mesh half-step shifts `(s1, s2, s3)` (`0` or `1`) |
| `xc` | `"pbe"` | Exchange-correlation functional (`"lda_pz"`, `"lda_pw"`, `"pbe"`, `"r2scan"`, ...) |
| `nbands` | `0` | Band count (`0`: automatic occupied + margin) |
| `empty_bands` | `None` | Replace the automatic empty-band margin, not compatible with an explicit positive `nbands` |
| `fixed_moment` | `None` | Total $N_\uparrow-N_\downarrow$; implies spin polarization with `spinpol=None` |
| `charge` | `None` | Whole-cell charge in $e$; otherwise read `atoms.info["charge"]` or use zero |
| `countercharge_z` | `None` | Fractional position of the fixed planar counterelectrode |
| `solvent_epsilon`, `solvent_zmin`, `solvent_zmax` | `None` | Permittivity and fractional endpoints of an ion-free planar dielectric interval |
| `target_fermi`, `target_work_function` | `None` | Alternative vacuum-relative electron potential or work-function target in eV |
| `charge_bounds` | `(-0.1, 0.1)` | Lower and upper whole-cell charges in $e$ for a potential target |
| `potential_tol`, `potential_maxiter` | `1e-4`, `32` | Absolute residual in eV and maximum interior trials after evaluating the bracket ends |
| `spinpol` | `None` | `None`: auto from initial magnetic moments; `True`/`False` explicit |
| `smearing` | `None` | `None` or `(name, width_eV)`, e.g. `("marzari-vanderbilt", 0.2)` |
| `symmetry` | `True` | Reduce k-mesh and symmetrize density/forces/stress via crystal space group |
| `remove_net_force` | `True` | Subtract mean grid drift only in neutral calculations without an applied field, gate or dielectric |
| `d3` | `False` | Add D3(BJ) dispersion (`"pbe"`, `"pbe_qe"`, `"r2scan"`; requires `dftd3`) |
| `reuse` | `True` | Keep `System` and electronic state across moves (`False` always starts cold) |
| `adopt_strain` | `0.005` | Max strain element for automatic `System.adopt` (`0` disables) |
| `fold` | `False` | Detect exact supercell repeats and solve via the primitive motif (`loupdft.folding`) |
| `dipole_correction` | `False` | Enable self-consistent Neugebauer–Scheffler $z$-dipole correction (requires $\mathbf{a}_1,\mathbf{a}_2$ in $xy$-plane, $\mathbf{a}_3 = (0,0,L_z)$) |
| `dipole_emaxpos` | `"auto"` | Fractional $z$ start of sawtooth turnaround ramp; `"auto"` centers the jump on the cell boundary for a gate or dielectric and in the largest vacuum gap otherwise |
| `dipole_eopreg` | `0.1` | Fractional width of sawtooth turnaround ramp in $(0, 1)$ |
| `dipole_eamp` | `0.0` | External electric field along $+z$ in **V/Å** (converted internally to Ha/Bohr) |
| `coulomb_truncation` | `"none"` | `"none"` or `"2d"` (Sohier et al. 2017 2D Coulomb cutoff; incompatible with `dipole_correction=True`, compatible with bare `dipole_eamp != 0`) |
| `scf` | `None` | Dictionary of additional raw engine parameters (in **Hartree atomic units**); automatically split into build-time and run-time keys via `split_params` |

### Asymmetric slab & electrostatic helpers

After any calculation, `LoupDFT` exposes helper methods in ASE units (**eV**, **Å**, **$e/\text{Å}^3$**, **$e\cdot\text{Å}$**):

- `calc.get_fermi_level()` → Fermi level in **eV**.
- `calc.get_work_functions()` → `(work_function_low_eV, work_function_high_eV)` defined as $V_{\text{vac}} - E_F$ from the purely electrostatic planar potential (`(nan, nan)` when `dipole_eamp != 0` or slab electrostatics is inactive).
- `calc.get_vacuum_levels()` → `(v_vac_low_eV, v_vac_high_eV)` in **eV**.
- `calc.get_planar_potential()` → `{"z", "v_elstat", "rho"}`: 1D `float64` arrays of length `n3`, with `z` in **Å** (`[0, L_z)`), `v_elstat = V_loc + V_H + V_saw` (excluding $V_{\text{xc}}$) in **eV**, and `rho` in **$e/\text{Å}^3$**.
- `atoms.get_dipole_moment()` / `calc.results["dipole"]` → `[0.0, 0.0, dipole_z_eA]` in **$e\cdot\text{Å}$** whenever `dipole_correction=True`, `dipole_eamp != 0`, or `coulomb_truncation="2d"` is active (raising `PropertyNotImplementedError` otherwise).

### Fixed charge and constant potential

Positive `charge` removes electrons; explicit `charge=0` overrides even a nonzero `atoms.info["charge"]`. Otherwise the calculator tracks changes to that info entry. For a charged periodic box the compensator is uniform; for a slab, choose a [fixed counterelectrode](plane-wave.md#charge-and-counterelectrodes). Its position determines which side is referenced and the capacitance. For example, for a slab centered around fractional $z=0.5$ with **ample vacuum** on both sides:

```python
# slab is an ASE Atoms, pp maps symbols to UPF paths. Use the same gate in both runs.
calc = LoupDFT(pseudopotentials=pp, ecut=1000, kpts=(2, 2, 1), xc="pbe",
               smearing=("marzari-vanderbilt", 0.1), spinpol=True,
               dipole_correction=True, dipole_emaxpos=0.95, countercharge_z=0.78,
               charge=0.05)
slab.calc = calc
F = slab.get_potential_energy()
print(calc.results["nelec"], calc.results["charge_per_area"], calc.get_work_functions())

# Use either target_work_function=W or target_fermi=-W, not both.
# Do not leave a fixed charge in slab.info when switching to potential control.
slab.info.pop("charge", None)
calc.set(charge=None, target_work_function=4.8, charge_bounds=(-0.1, 0.1))
omega = slab.get_potential_energy()
forces = slab.get_forces()
print(calc.results["charge"], calc.results["electron_mu"], calc.results["helmholtz_free_energy"])
q, m = slab.get_charges(), slab.get_magnetic_moments()
calc.close()
```

The numerical target and bracket are illustrative. Start with fixed-charge runs to choose a stable, metallic interval spanning the target. Specify a fixed `countercharge_z` even at zero charge, positive-width smearing, and either the dipole correction or the 2D cutoff. With a gate, the default dipole jump is centered on the cell boundary; keep the jump and gate fixed across geometries. Do not apply a simultaneous external field. The selected side must have a flat, low-density sample **beyond** the gate matching the conjugate potential to within 0.02 eV. Increase vacuum or move the gate if the check fails. For an optional [planar dielectric](plane-wave.md#fixed-planar-dielectric), keep the interval between the slab and gate clear of all atoms.

Each trial is a separate converged SCF, one live `System` at a time. The solver brackets `electron_mu` $=dF/dN$ on the stable branch and requires the actual eV residual to meet `potential_tol`. An unbracketed target, failed SCF or unresolved residual raises an error. This assumes a continuous branch; check for competing magnetic states and vacuum electron spill. The absolute target is **not** a potential versus SHE. `get_fermi_level()` is the raw cell-gauge Fermi level; `get_work_functions()` reports two sampled surface values, not the reservoir potential.

- `calc.results["nelec"]`, `["charge"]` and `["charge_per_area"]` report the electron count, net charge ($e$) and **whole-cell** net charge divided by $|\mathbf a_1\times\mathbf a_2|$ ($e/\mathrm{Å}^2$), **not** a partition between faces.
- With a gate, `["electron_mu"]` and `["work_function"]` are the achieved conjugate electron potential and its negative (eV). At fixed potential `["grand_potential"]`, `["energy"]` and `["free_energy"]` all equal $\Omega=F-\mu_\text{target}N$; `["helmholtz_free_energy"]` retains $F$, including D3 if enabled. At stationarity the implicit charge response cancels from the derivative of $\Omega$, so the fixed-$N$ forces at the solution are its forces. Do not subtract their mean. Stress is unavailable with net charge, a gate or a dielectric.
- `slab.get_charges()` and `slab.get_magnetic_moments()` request [Hirshfeld valence labels](plane-wave.md#occupied-and-empty-bands) ($e$, $\mu_B$) together from the converged density, without a second SCF. Their sums reproduce the cell charge and spin moment. Ask before `close()`. With `fold=True`, charge, fixed moment and band counts refer to the full input cell and atomic labels are mapped back to its original order.
- **Field-induced charge:** compare two converged calculations differing only by `dipole_eamp`. `field_calc.get_induced_charge(zero_field_calc, zmin, zmax)` returns $-A\int_{z_\min}^{z_\max}[\bar n_E(z)-\bar n_0(z)]\,dz$ in $e$ (positive for electron depletion), using a periodic linear interpolant and Å bounds within `[0, Lz]`. Use identical geometry, total charge, grid and slab boundary conditions. A dipole-corrected reference retains its planar profile after `close()`. Divide by area for a surface density and check sensitivity to the dividing plane. `dipole_jump_charge` instead diagnoses density in the sawtooth turnaround.

## Molecular ASE calculator & geometry optimization (`loupdft.molecular_opt`)

For finite molecules on the native GPU Gaussian engine, `loupdft.molecular_opt` provides an ASE `Calculator` (`NativeCalculator`) and high-level relaxation helpers covering both **closed-shell (`NativeRKS`, `spin=0`)** and **open-shell (`NativeUKS`, `spin > 0`)** molecules, with optional **implicit solvation (`solvent`)** and **explicit/polarizable embedding (`embedding`)**:

```python
from loupdft.molecular_opt import NativeCalculator, optimize, optimize_shielding
from loupdft.solvation import ImplicitSolvent

solv = ImplicitSolvent(method="cpcm", solvent="water")

# Optimize an open-shell radical or closed-shell molecule in implicit solvent (positions in Angstrom)
res = optimize(
    symbols=["N", "O", "O"],
    positions=[[0.0, 0.0, 0.0], [1.098, 0.0, 0.463], [-1.098, 0.0, 0.463]],
    xc="pbe0",
    basis="def2-tzvp",
    spin=1,                  # dispatches to NativeUKS automatically
    solvent=solv,
    fmax=0.01,               # eV/Angstrom
    optimizer="bfgs",        # "bfgs", "lbfgs", or "fire"
)
print(f"Converged={res.converged} in {res.steps} steps, E={res.energy:.8f} Ha")

# Or optimize and immediately evaluate native GPU GIAO shielding at the relaxed geometry:
# opt_res, sigma, iso = optimize_shielding(symbols, positions, xc="pbe0", basis="pcSseg-2", solvent=solv)
solv.close()
```

Key behavior of `NativeCalculator` and `molecular_opt`:

- **Properties & units:** `NativeCalculator` implements `energy` (eV) and `forces` (eV/Å) via `mf.nuc_grad()`; `optimize()` returns `OptResult(symbols, positions, energy, converged, steps, forces)` with `positions` in Å, `energy` in Hartree, and `forces` in eV/Å.
- **Orbital warm-start:** Each step re-orthonormalizes the previous step's converged occupied orbitals (both $\alpha$ and $\beta$ channels for UKS) in the new geometry's overlap matrix $S$ to seed `dm0`.
- **Analytic-gradient constraints:** `NativeCalculator` enforces single-GPU dense DF (`fit_method="dense"`, `k_method="df"`, no `k_local`, no `neural_xc_hook`) and supports functionals with analytic GPU XC gradients (`hf`, `lda`, `pbe`, `pbe0`). `calc.history` records `(e_tot_Ha, max_grad_Ha_Bohr, cycles, t_scf_s, t_grad_s)` per call.
- **Batch relaxation:** `optimize_many(molecules, **kwargs)` relaxes a sequence of `(symbols, positions)` sequentially on one GPU, capturing any per-molecule exception in place so the batch continues.

## QM/MACE explicit-solvent workflows (`loupdft.qmml`)

`loupdft.qmml` is a pure-MIT Python orchestrator bridging LoupDFT's solvated/embedded molecular GTO engine with **LoupMD**'s `MACE-POLAR-1-M/-L` foundation models (`loupmd` is imported strictly lazily inside runtime methods and never linked against `libloupdft.so`):

- **Mode A — Snapshot GIAO / pNMR (`SnapshotNMRPipeline`, `SnapshotNMRConfig`):**
    - Drives or ingests explicit-solvent MD trajectories, unwraps solutes and carves whole-molecule droplets across general triclinic PBC (`unwrap_and_carve_droplet`), aligns snapshots with proper-rotation Kabsch superposition (`kabsch_align`) for warm-start density reuse (`reorthonormalize_dm0`), and rotates shielding tensors back (`rotate_shielding_tensors`).
    - Supports five coupling levels (`"0"` implicit continuum, `"1"` QM cluster + continuum, `"2"` electrostatic embedding, `"3a"` bidirectional `PolarMacePolarizer`, `"3b"` variational Thole PE) for both closed-shell GIAO (`NativeRKS`) and open-shell Curie pNMR (`NativeUKS`), matched-solvent internal referencing (`internal_chemical_shift`, `bms_external_correction_ppm`), block-averaged SEM tracking (`block_average_sem`, `convergence_curve`), and multi-workstation sharding (`run_on_frames(..., shard_idx=..., num_shards=...)`, `merge_shards`).
- **Mode B — Coupled QM/ML-MD (`CoupledQMMLMD`, `CoupledMDConfig`):**
    - Runs symplectic Velocity-Verlet NVE (`integrator="nve"`) or BAOAB Langevin NVT (`integrator="baoab"`) under either **additive QM/MACE** (`scheme="additive"`, with exact variational `MACE-POLAR-1` Fock adjoint `polarizer_mode="variational"` for conservative NVE dynamics) or **mechanical subtractive ONIOM** (`scheme="oniom"`), across both closed-shell and open-shell QM cores.

See [Solvation, Embedding & QM/MACE](solvation-and-qmml.md) for the full physics, parameter tables, and end-to-end runnable workflows.

## D3(BJ) dispersion (`loupdft.dispersion`)

`loupdft.dispersion` wraps `simple-dftd3` (the `dftd3` Python package) to evaluate Grimme's D3 dispersion energy, forces, and virial stress with Becke–Johnson rational damping on the host in milliseconds, in Hartree atomic units (stress convention $\sigma = -\frac{1}{\Omega}\frac{\partial E}{\partial \varepsilon}$):

```python
from loupdft import dispersion

if dispersion.available():
    d = dispersion.d3(cell_bohr, atomic_numbers, frac, xc="r2scan", gradients=True)
    # d["energy"] (Ha), d["forces"] (Ha/Bohr), d["stress"] (Ha/Bohr^3)
```

- **Supported functionals (`D3_METHODS`):** `"pbe"`, `"pbe_qe"` (both use `"pbe"` damping parameters), and `"r2scan"`.
- **Energy-only mode:** Passing `gradients=False` computes only the energy (used automatically by ASE `LoupDFT(..., d3=True)` for energy-only requests; cuts 216-atom evaluation from 39 ms to 15 ms).

!!! warning "Finite-difference stress smoothness in `simple-dftd3`"
    Analytical D3 forces agree with finite differences to $10^{-9}\text{ Ha/Bohr}$. However, because `simple-dftd3` sums pairs and coordination numbers inside fixed cutoff spheres (60 Bohr for pairs, 40 Bohr for coordination numbers and three-body terms), the energy is not strictly smooth in strain: along fine strain scans ($5\times 10^{-6}$ steps on Si$_2$O$_2$), the slope jumps by up to 8% as atoms cross the 40 Bohr coordination sphere, so finite-difference stress differs from the analytical virial by $7\times 10^{-4}$ to $4\times 10^{-3}$.

## Phonon force constants (`loupdft.phonons`)

`loupdft.phonons` computes the $(3N \times 3N)$ harmonic force-constant matrix $C_{3a+i,\,3b+j} = \partial^2 E / (\partial u_{ai}\,\partial u_{bj})$ ($\text{Ha}/\text{Bohr}^2$) and $q = 0$ zone-center vibrational frequencies of a periodic cell by central finite differences ($\pm\delta$ along $x, y, z$).

Instead of evaluating all $6N$ signed displacements, `force_constants()` queries `System.invariant_operations`—the space-group operations under which the **discretized** calculation (FFT grids and k-point mesh) is invariant—and groups signed Cartesian displacements into symmetry-equivalent classes via `displacement_classes()`. Only one representative displacement per class is solved using warm restarts (`System.set_positions`), and the remaining force vectors are reconstructed by rotation and atom permutation.

```python
from loupdft.system import System
from loupdft import phonons

# Build with symmetry=False because individual atoms will be displaced
with System(cell=cell, species=["Li.upf", "F.upf"], atom_species=atom_species, frac=frac,
            ecut=20.0, xc="r2scan", symmetry=False) as s:
    res = phonons.force_constants(s, delta=0.02, symmetry=True, scf_rtol=1e-10, scf_etol=1e-12)

wavenumbers_cm1 = phonons.frequencies(res["force_constants"], masses_amu)
print(f"Ran {res['calculations']} / {res['displacements']} displacements")
print("Max raw asymmetry (Ha/Bohr^2):", res["asymmetry"])
print("Frequencies (cm^-1):", wavenumbers_cm1)
```

Measured performance and constraints:

- **Measured timings (RTX 4000 Ada, `delta=0.02` Bohr, `scf_rtol=1e-10`):** Cubic LiF$_8$ with r2SCAN at $\Gamma$ computes **2 displacements instead of 48** in **0.75 s** (vs. 5.94 s for all 48, agreeing to $1\times 10^{-8}\text{ Ha/Bohr}^2$). Si$_8$ PBE on a $2\times 2\times 2$ mesh computes **1 of 48** in **1.48 s** (vs. 30.5 s, agreeing to $5\times 10^{-9}\text{ Ha/Bohr}^2$).
- **System requirements:** The `System` **must** be built with `symmetry=False` (because moving a single atom breaks crystal symmetry). Spin-polarized systems (`nspin=2`) disable symmetry reduction automatically so magnetic symmetry is not assumed. Tight SCF tolerances near `scf_rtol=1e-9`–`1e-10` are recommended for accurate force differences over $2\delta$.
- **Scope:** Computes the $q=0$ dynamical matrix of the given cell (covering all wave vectors that fold onto $\Gamma$ of that supercell); no LO–TO non-analytic correction and no Fourier interpolation across the Brillouin zone. `frequencies()` returns wavenumbers in $\text{cm}^{-1}$ (negative values denote imaginary modes, using `phonons.WAVENUMBER`).

## Elastic constants (`loupdft.elastic`)

`loupdft.elastic` computes clamped-ion elastic stiffness constants $C_{ij} = \partial\sigma_i / \partial\varepsilon_j$ (Voigt order `xx, yy, zz, yz, xz, xy`, engineering shears $\gamma_{yz} = 2\varepsilon_{yz}$, tensile-positive stress) by central finite differences of the stress tensor at constant reference plane-wave basis (`basis_cell`). Strained cells automatically warm-start from a converged reference `System` via `System.adopt` when compatible.

- **`elastic.stiffness(st, params, h=1e-3, **scf)`:** Applies all 6 Voigt strains $\pm h$ (**12 calculations**), returning `stiffness`, `symmetric`, `asymmetry`, and `calculations` for any crystal system.
- **`elastic.cubic(st, params, h=1e-3, **scf)`:** For a cubic crystal aligned with the Cartesian axes, applies **one composite strain** $\varepsilon_{xx} = \pm h$ combined with engineering shear $\gamma_{yz} = \pm h$ (**2 calculations** total). Because normal and shear responses decouple in cubic symmetry, $\sigma_{xx}$ yields $C_{11}$, $\sigma_{yy}$ and $\sigma_{zz}$ yield $C_{12}$, and $\sigma_{yz}$ yields $C_{44}$—cutting wall time by 25–33% compared with separate normal and shear strains while agreeing to $5\times 10^{-4}\text{ GPa}$.

```python
from loupdft import elastic

st = dict(cell=cell, species=["Si_ONCV_PBE-1.1.upf"], atom_species=atom_species, frac=frac)
params = dict(ecut=15.0, xc="pbe", kmesh=(4, 4, 4), symmetry=True)

c = elastic.cubic(st, params, h=1e-3, scf_etol=1e-12, scf_rtol=1e-10)
print(f"C11={c['C11_GPa']:.2f} GPa, C12={c['C12_GPa']:.2f} GPa, "
      f"C44={c['C44_GPa']:.2f} GPa, B={c['bulk_modulus_GPa']:.2f} GPa")
print("Cubic symmetry residual (Ha/Bohr^3):", c["residual"])
```

Note that `elastic` keeps fractional coordinates fixed (clamped-ion constants, no internal ionic relaxation) and evaluates constants about the given cell (including any nonzero background pressure). Conversion constant: `elastic.GPA = 29421.02648438959` ($\text{GPa}$ per $\text{Ha}/\text{Bohr}^3$). When `dipole_correction=True`, `dipole_eamp != 0`, or `coulomb_truncation="2d"` is set, `elastic.stiffness()` and `elastic.cubic()` refuse out-of-plane shear strains (`yz`, `xz`) that tilt $\mathbf{a}_3$ off $z$.

## Supercell k-point folding (`loupdft.folding`)

When a supercell is an exact translational repeat of a smaller motif ($n$ copies with integer supercell matrix $S$, $\mathbf{A}_{\text{super}} = S \mathbf{A}_{\text{motif}}$), Bloch's theorem splits a calculation of the supercell at $\mathbf{k}$ into $n$ independent motif calculations at the folded reciprocal cosets $\mathbf{q} = (\mathbf{k} + \mathbf{j}) S^{-\mathsf{T}}$ (with $\mathbf{q}$ and $-\mathbf{q}$ merged by time-reversal symmetry). Because dense subspace algebra scales as $O(N_{\text{atoms}}^3)$ in the supercell but linearly in the number of folded k-points, solving the motif is dramatically faster: on a **216-atom silicon supercell** composed of 27 copies of a distorted 8-atom motif, folding ran **30 to 58× faster** than solving the 216-atom cell directly.

```python
from loupdft import folding

st = dict(cell=supercell, species=["Si_ONCV_PBE-1.1.upf"], atom_species=atom_species, frac=frac)
params = dict(ecut=15.0, xc="r2scan")

out = folding.calculate(st, params, derivatives=True)
print(f"Folded {out['copies']} copies -> {out['nk']} motif k-points")
print("Supercell energy (Ha):", out["energy"])
print("Exact supercell FFT grid:", out["supercell_fft"])
```

You can also inspect motifs manually with `f = folding.find(st, tol=1e-8)` (returns `None` unless non-trivial translations exist within `tol` Bohr), `f.kpoints(kmesh=..., kshift=...)`, and `f.unfold(energy, forces, stress)`. In ASE, pass `LoupDFT(..., fold=True)` to enable automatic folding; moving all motif copies identically keeps warm restarts, while breaking the repeat falls back transparently to the full cell (`copies == 1`).

!!! warning "When NOT to fold (`fold=False` by default)"
    Folding is exact only when the **electronic ground state** shares the atomic translations:

    - Do not use `fold=True` for spontaneous symmetry-breaking states in cells of identical species (e.g., antiferromagnetism without distinct species labels, charge-density waves, Jahn–Teller / polaron localization).
    - Without smearing, the motif fills its lowest bands independently at every folded k-point whereas the supercell fills its lowest states globally; these agree for insulators, but if bands overlap across folded k-points, provide a **smearing** so all k-points share one Fermi level.
    - Exact digit-for-digit agreement with the unfolded supercell holds on the repeated motif FFT grid `out["supercell_fft"]` (a supercell's own default FFT grid may be slightly coarser).
    - With `dipole_correction=True`, `dipole_eamp != 0`, or `coulomb_truncation="2d"`, folding only allows **in-plane** ($x, y$) repeats; repeats along $z$ are rejected (returning `copies == 1` in `LoupDFT(..., fold=True)`).

## Concurrent multi-cell GPU labeling (`loupdft.concurrent`)

Small and medium unit cells leave many GPU streaming multiprocessors underutilized between short kernels and host synchronizations. For generating machine-learned interatomic potential (MLIP) training data (e.g., active learning loops for LoupGYM / LoupMD), `loupdft.concurrent` runs several independent `System` instances concurrently on **one GPU** from Python host threads. Each `System` owns its CUDA stream, cuBLAS/cuSOLVER handles, device arena, and page-locked bounce buffer, and `ctypes` releases the Python GIL during every C call.

```python
import loupdft
from loupdft.concurrent import label

structures = [
    dict(cell=c, species=["Si_ONCV_PBE-1.1.upf"], atom_species=sp, frac=fr, kmesh=(3, 3, 3), symmetry=True)
    for c, sp, fr in my_dataset
]

# Common parameters passed as keyword arguments; per-structure dict keys override them
labels = label(structures, workers=4, forces=True, stress=True, ecut=15.0, xc="r2scan")

# Optionally reclaim pooled GPU arenas after a batch completes
print("Cached devices before release:", loupdft.cached_devices())
loupdft.release_cached_devices()
```

For custom per-item callbacks (for example, computing NMR or running a short relaxation per structure), use `loupdft.concurrent.map_concurrent(fn, items, workers=4)`. In both helpers, the **first item runs alone** so process-wide initialization (library load, cuBLAS emulation crossover calibration, radial form-factor cache) happens cleanly without contention.

### Device pool and measured throughput

When a `System` closes, LoupDFT retains its device context—CUDA stream, library handles, cleared memory arena, and up to 64 cuFFT plans—in a process-wide pool (up to **8 cached devices**, capped at **1/8 of total GPU memory**). Reusing pooled devices cuts small-cell construction from 9–15 ms to **3–6 ms** and teardown from 1.2 ms to **0.01–0.02 ms**, producing results identical to fresh devices.

- Call `loupdft.release_cached_devices()` to free pooled GPU memory explicitly (returns the number of freed devices), or `loupdft.cached_devices()` to inspect the count.
- Set `LOUPDFT_DEVICE_POOL=0` in the environment before starting Python to disable device pooling altogether (see [Environment Variables](../reference/environment.md)).

Measured throughput on one RTX 4000 Ada (20 GB) for full SCF + forces + stress:

| Dataset | 1 thread (before pool) | 1 thread (with pool) | 4 threads (before pool) | 4 threads (with pool) |
| --- | --- | --- | --- | --- |
| 24 small cells (Si$_2$ $4\times 4\times 4$, GaN $2\times 2\times 2$, water $\Gamma$) | 8.2 cells/s | 9.2 cells/s | 13.9 cells/s | **16.4 cells/s** (~1.8×) |
| 16 medium cells (Si$_8$ $3\times 3\times 3$, LiF$_8$ $2\times 2\times 2$) | 1.75 cells/s | 1.77 cells/s | 2.37 cells/s | **2.55 cells/s** |

Practical notes:

- **VRAM budget:** `workers` systems reside on the GPU simultaneously, so ensure `workers * arena_size` fits inside available VRAM (three to four workers typically saturate an RTX 4000 Ada).
- **Numerical agreement:** Concurrent labeling agrees with sequential execution to $10^{-13}\text{ Ha}$ ($10^{-15}\text{ Ha/Bohr}$ in forces), though not bit-for-bit.
- **Homogeneous packed labeling (`System.label_packed`):** When labeling multiple frames that share the exact same cell, species, atom order, cutoff, and k-points, `s.label_packed(frames, forces=True)` solves all frames simultaneously as channels of a single batched Hamiltonian and LOBPCG solve (returns a list of `{energy, converged, iterations, forces}` dicts without modifying `s`'s own state). Current restrictions: norm-conserving, `nspin=1`, `real_gamma=0`, `symmetry=False`, double precision, single GPU, no DFT+U, no `k_window`, and no slab electrostatics.

## Diagnostic hooks (`loupdft.hooks`) and Quantum ESPRESSO helpers (`loupdft.qe`)

### Operator-level diagnostic hooks (`loupdft.hooks`)

`loupdft.hooks` wraps the C test entry points (`ldft_test_*` in [`include/loupdft.h`](../reference/c-api.md)) so individual GPU operators can be checked directly against NumPy or Libxc oracles without running a full SCF:

| Function | What it tests |
| --- | --- |
| `fft3d(x, direction)` | Batched dense 3D FFT on `[batch, n1, n2, n3]` (`complex128` or `complex64`) |
| `orthonormalize(x, real=False, single=False)` | Three-tier orthonormalization ladder on `[nks, nb, npw]`, returning `(out, tier)` |
| `reduce_dot(x, y)` | Device dot-product reduction |
| `special(xyz, x)` / `special6(xyz, x)` | Device solid/real spherical harmonics ($l \le 3$ with gradients; $l \le 6$) and spherical Bessel functions |
| `gaunt(lmax)` | Real-harmonic Gaunt coefficient tensor |
| `occupations(eps, kweight, nelec, smearing, width, nspin=1)` | Host occupation & Fermi-level solver across all 5 smearing schemes |
| `table_eval(system, species, kind, q, ibeta=0)` | Device interpolation of radial tables (`vloc_sr`, `rho_core`, `rho_atom`, `beta`) |
| `ewald(cell, frac, z, eta_scale=1.0)` | Ewald energy, forces, and stress in Hartree units |
| `xc_points`, `xc_points_unpolarised`, `xc_points_tau` | Pointwise device LDA, PBE, and r2SCAN kernels and derivatives |

Committed systems also expose `s.op(name, inp, out_dtype, out_shape)` (`ldft_system_test_op`, see `src/api/system_ops.cu`) and `s.potential(rho)` for frozen-density operator checks. These diagnostic hooks are intended for operator-level verification and debugging and are not a frozen stability-guaranteed ABI.

### Quantum ESPRESSO oracle helper (`loupdft.qe`)

`loupdft.qe` drives `pw.x` (Quantum ESPRESSO 7.6 by default) as an end-to-end verification oracle, converting QE's Rydberg outputs to Hartree, Ha/Bohr, and Ha/Bohr$^3$ and caching parsed JSON results by input text, QE version, and SHA-256 hashes of every UPF file:

```python
from loupdft import qe

if qe.available():
    ref = qe.run(
        cell=cell, species=species, atom_species=atom_species, frac=frac,
        ecut=15.0, kpts=kpts, weights=weights, xc="pbe_qe", fft=s.fft_dims,
        hubbard={0: ("3d", 0.15)}, hubbard_projectors="ortho-atomic",
    )
    print("QE 7.6 energy (Ha):", ref["energy"])
```

Key utilities: `available()`, `write_input(...)`, `parse_output(text)`, `run(nproc=4, timeout=1800, **kw)`, `cache_key(text, species)`, and `pw_version(out)`. Controlled via environment variables `LOUPDFT_PW`, `LOUPDFT_QE_VERSION` (default `"7.6"`), `LOUPDFT_QE_CACHE` (default `tests/_qe_cache`), and `LOUPDFT_QE_CACHE_ONLY=1` (serve cached oracle JSON files on machines without `pw.x`). See [Oracle Verification](../verification.md) and [Environment Variables](../reference/environment.md).
