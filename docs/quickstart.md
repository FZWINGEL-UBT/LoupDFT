# Quickstart

This page walks through five minimal, verified workflows: plane-wave SCF with forces and stress, the ASE calculator, native molecular GTO SCF and gradients, crystal GIPAW and molecular GIAO NMR shielding, and a post-SCF `TenXC.screened` energy evaluation.

Before running these examples, build `libloupdft.so` and set `PYTHONPATH` and `LOUPDFT_LIB` (or `LOUPDFT_ARCH`) as described in [Install & Build](install.md).

## 1. Plane-wave SCF, forces, and stress (`System`)

`loupdft.system.System` works strictly in **Hartree atomic units** (Bohr, Hartree, Ha/Bohr, Ha/Bohr³). Use it as a context manager so its GPU context is returned to the device pool when finished:

```python
import numpy as np
from loupdft.system import System

a = 10.2  # lattice parameter in Bohr
cell = 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
frac = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])

with System(
    cell=cell,
    species=["Si_ONCV_PBE-1.1.upf"],
    atom_species=[0, 0],
    frac=frac,
    ecut=15.0,               # plane-wave cutoff in Hartree
    kmesh=(4, 4, 4),         # Monkhorst-Pack mesh
    symmetry=True,           # space-group reduction
    xc="pbe",                # "lda_pz", "lda_pw", "pbe", "r2scan"
) as s:
    res = s.scf()
    deriv = s.forces_and_stress()

print(f"Converged: {res['converged']} in {res['iterations']} iterations")
print(f"Free energy (Ha):   {res['energy']:.10f}")
print(f"Forces (Ha/Bohr):\n{deriv['forces']}")
print(f"Stress (Ha/Bohr^3):\n{deriv['stress']}")
```

Calling `s.forces_and_stress()` computes forces and stress in one pass, sharing common terms (roughly 25–33% faster than calling `s.forces()` and `s.stress()` separately). See [Plane-Wave DFT](guide/plane-wave.md) for pseudopotential types, smearing, collinear spin, and precision controls.

## 2. ASE calculator (`LoupDFT`)

`loupdft.calculator.LoupDFT` exposes standard **ASE units** (eV, Å, eV/Å, and Voigt stress in eV/Å³) while keeping the underlying GPU `System` alive across position updates for automatic warm restarts:

```python
from ase.build import bulk
from loupdft.calculator import LoupDFT

atoms = bulk("Si", "diamond", a=5.43)
atoms.calc = LoupDFT(
    pseudopotentials={"Si": "Si_ONCV_PBE-1.1.upf"},
    ecut=400.0,              # eV
    kpts=(4, 4, 4),
    xc="r2scan",
    symmetry=True,
    d3=False,                # set True for D3(BJ) via simple-dftd3
    scf={"scf_etol": 1e-9},  # optional engine SCF parameters
)

energy = atoms.get_potential_energy()  # eV
forces = atoms.get_forces()            # (natoms, 3) eV/A
stress = atoms.get_stress()            # Voigt (6,) eV/A^3
print(f"E = {energy:.6f} eV, max |F| = {abs(forces).max():.3e} eV/A")

atoms.calc.close()
```

For metallic or spin-polarized structures, pass `smearing=("marzari-vanderbilt", 0.2)` (width in eV). When only positions move (relaxations or MD), the calculator calls `set_positions()` to warm-start from the previous wavefunctions and extrapolated density; when the cell changes by less than `adopt_strain` (default `0.005`), it transfers the converged wavefunctions via `System.adopt()`. See [Workflows & ASE](guide/workflows-and-ase.md).

## 3. Native molecular GTO SCF and gradients (`NativeRKS`)

`loupdft.gto_scf.NativeRKS` runs closed-shell Gaussian Kohn-Sham SCF (`"hf"`, `"lda"`, `"pbe"`, `"pbe0"`) with GPU density fitting, GPU Becke-grid XC, and analytic nuclear gradients (`nuc_grad()`):

```python
from pyscf import gto
from loupdft.gto_scf import NativeRKS

mol = gto.M(
    atom="O 0 0 0.12; H 0 0.76 -0.47; H 0 -0.76 -0.47",
    basis="def2-tzvp",
    unit="Angstrom",
    verbose=0,
)

mf = NativeRKS(
    mol,
    xc="pbe0",
    auxbasis="def2-universal-jkfit",
    grid_level=3,
    coarse_grid_level=0,     # early cycles on level-0 grid
    coarse_switch=1e-2,      # switch to grid_level when max |[F, D]| < 1e-2
    single_switch=1e-4,      # FP32 K until max |[F, D]| < 1e-4, then FP64 ref + delta
)
e_tot = mf.kernel()          # Hartree
grad = mf.nuc_grad()         # (natm, 3) Ha/Bohr

print(f"Converged: {mf.converged} in {mf.cycles} cycles, E = {e_tot:.10f} Ha")
print(f"Max gradient component: {abs(grad).max():.6f} Ha/Bohr")
```

For large molecules, `NativeRKS` also supports sparse local density fitting (`fit_method="local"`) and GPU seminumerical exchange (`k_method="cosx"`), as well as ASE geometry optimization via `loupdft.molecular_opt`. See [Molecular GTO & DF-RKS](guide/molecular-gto.md).

## 4. NMR shielding: crystal GIPAW and molecular GIAO

=== "Crystal GIPAW (`System.nmr`)"

    Build `System` with `nmr=1` and GIPAW-equipped UPF v2 pseudopotentials, converge the SCF tightly, then call `s.nmr()`:

    ```python
    import numpy as np
    from loupdft.system import System

    a = 4.6415377  # alpha-quartz, Bohr
    cell = a * np.array([[1.0, -1.7320581, 0.0], [1.0, 1.7320581, 0.0], [0.0, 0.0, 2.2]])
    frac = np.array([
        [0.4701, 0.0, 1.0 / 3.0], [0.0, 0.4701, 2.0 / 3.0], [-0.4701, -0.4701, 0.0],
        [0.4139, 0.2674, 0.2144], [-0.2674, 0.1465, 0.5477333333], [-0.1465, -0.4139, 0.8810666667],
        [0.2674, 0.4139, -0.2144], [0.1465, -0.2674, 0.4522666667], [-0.4139, -0.1465, 0.1189333333],
    ])
    atom_species = [0, 0, 0, 1, 1, 1, 1, 1, 1]

    with System(
        cell=cell,
        species=["Si.pbe-tm-gipaw.UPF2", "O.pbe-tm-gipaw.UPF2"],
        atom_species=atom_species,
        frac=frac,
        ecut=25.0,
        kmesh=(3, 3, 3),
        kshift=(1, 1, 1),
        symmetry=True,
        xc="pbe",
        nmr=1,               # size device arena for GIPAW NMR
    ) as s:
        s.scf(scf_etol=1e-12, scf_rtol=1e-10)
        nmr = s.nmr(q=0.01)

    print("Isotropic shieldings (ppm):", nmr["iso"])
    print("Total tensor shape:", nmr["total"].shape)  # (natoms, 3, 3) ppm
    ```

=== "Molecular GIAO (`loupdft.molecular_nmr`)"

    `shielding(..., device="native")` runs the full closed-shell SCF and GIAO CPHF response on LoupDFT's GPU GTO engine (use `"pcSseg-2"` with `basis_set_exchange` installed, or a built-in PySCF basis such as `"def2-tzvp"`):

    ```python
    from loupdft.molecular_nmr import shielding

    symbols = ["O", "H", "H"]
    positions = [
        [0.0,  0.00,  0.12],
        [0.0,  0.76, -0.47],
        [0.0, -0.76, -0.47],
    ]

    sigma, iso = shielding(
        symbols,
        positions,
        xc="pbe0",
        basis="pcSseg-2",
        auxbasis="def2-universal-jkfit",
        grid_level=3,
        device="native",
    )
    print("Isotropic shieldings (ppm):", iso)
    print("Full tensors shape:", sigma.shape)  # (natm, 3, 3) ppm
    ```

If you already hold a converged `NativeRKS`, PySCF, or GPU4PySCF closed-shell mean field `mf`, pass it directly to `loupdft.molecular_nmr.giao_shielding(mf)`. See [NMR Shielding (GIPAW & GIAO)](guide/nmr.md).

## 5. TenXC post-SCF energy (`TenXC.screened`)

`TenXC.screened(mol)` provides the opt-in experimental closed-shell fifth-rung energy preset (range-separated `sr-r2SCAN` SCF at $\mu = 0.42\ \mathrm{bohr}^{-1}$ followed by screened long-range direct RPA, semi-canonical singles `lr-rSE`, opposite-spin correlation, and UEG shift, evaluated on `def2-TZVP`):

```python
from pyscf import gto
from loupdft.tenxc import TenXC

mol = gto.M(
    atom="O 0 0 0.12; H 0 0.76 -0.47; H 0 -0.76 -0.47",
    basis="def2-tzvp",
    unit="Angstrom",
    verbose=0,
)

tx = TenXC.screened(mol)
e_tot = tx.kernel()

print(f"E_tot   = {e_tot:.10f} Ha")
print(f"E_base  = {tx.e_base:.10f} Ha")
print(f"rSE     = {tx.e_c_rse:+.8f} Ha")
print(f"lr-dRPA = {tx.e_c_drpa:+.8f} Ha")
print(f"sr-OS   = {tx.e_c_sr_os:+.8f} Ha")
print(f"pure-SR = {tx.e_c_pure_sr:+.8f} Ha")
print(f"UEG     = {tx.e_c_ueg:+.8f} Ha")
```

For the full mathematical formulation, the general `TenXC(...)` constructor, multi-GPU response splitting (`response_gpus`), and screening caveats, see [TenXC Functional](tenxc.md).

## Where to go next

- **Plane-wave physics and tuning:** [Plane-Wave DFT](guide/plane-wave.md), [DFT+U](guide/dft-plus-u.md), [Eigensolvers & SCF Mixing](guide/solvers-and-mixing.md), [Warm Restarts & XL-BOMD](guide/restarts-and-xlbomd.md), and [Workflows & ASE](guide/workflows-and-ase.md).
- **Molecular & NMR guides:** [Molecular GTO & DF-RKS](guide/molecular-gto.md), [NMR Shielding (GIPAW & GIAO)](guide/nmr.md), and [TenXC Functional](tenxc.md).
- **Internals, benchmarks, and reference:** [Architecture](architecture.md), [Performance Benchmarks](benchmarks.md), [Limitations & Roadmap](limitations.md), [Python API](reference/api.md), and [Environment Variables](reference/environment.md).
