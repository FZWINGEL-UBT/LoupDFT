# LoupDFT

A plane-wave Kohn-Sham DFT engine that keeps the whole self-consistent cycle on one GPU. C++20 and CUDA,
built layer by layer from the blueprint in `Architecture.md.txt`; every operator was checked against an
independent oracle before the layer above used it. `PLAN.md` is the build record: gates, measurements,
deviations from the blueprint and what the oracles taught.

This is research code under construction. Read "What is not built" before relying on it.

## What it computes

- Norm-conserving pseudopotentials (UPF v2), with or without a non-linear core correction.
- Exchange-correlation: LDA (PZ81, PW92), PBE and the r2SCAN meta-GGA; kernels are generated with SymPy and
  agree pointwise with Libxc 7.
- Spin-polarised (collinear) calculations, five smearing schemes, Monkhorst-Pack meshes reduced by the
  crystal's space group (found by the engine).
- Total (free) energy, forces and the stress tensor; D3(BJ) dispersion through simple-dftd3.
- DFT+U in Dudarev's form on an atomic shell of the pseudopotential file (per species, e.g. Fe 3d).
- Eigensolvers: three-block LOBPCG (default), two-block Davidson, Chebyshev-filtered subspace iteration,
  all batched over k-points and spins.
- Anderson mixing with LDOS preconditioning for metals in long cells (slabs), or a Kerker filter.
- A precision schedule: single-precision wavefunctions first, then double-precision Ritz vectors with
  single-precision search directions; convergence is declared in double precision only.
- Real wavefunctions when the only k-point is Gamma: half the coefficients, two wavefunctions per transform,
  real matrix products (chosen automatically; `real_gamma=0` switches it off).
- Warm restarts: when only the atoms move, `System.set_positions` keeps the basis, the wavefunctions and a
  density extrapolated from the last geometries.
- A Python wrapper (`loupdft.System`) and an ASE calculator (`loupdft.calculator.LoupDFT`) that keeps its
  system along a relaxation or a trajectory and computes forces and stress only when asked.

## How it was checked

| What | Against | Agreement |
| --- | --- | --- |
| FFTs, reductions | NumPy | 1e-13 |
| Ewald energy, forces, stress | Madelung constants, an independent sum | 1e-12 |
| Hartree, local potential, ionic fields | NumPy reference on frozen densities | 1e-11 |
| LDA, PBE, r2SCAN kernels | Libxc 7 (through PySCF), 200000 points each | 1e-11 (r2SCAN 1e-10) |
| `H psi`, density, kinetic energy density | explicit dense plane-wave matrices | 1e-11 |
| Fixed-potential eigenvalues | dense diagonalisation | 1e-10 Ha |
| SCF free energy, 15 systems | Quantum ESPRESSO 7.5 | 2e-9 to 2.7e-8 Ha/atom |
| Forces and stress (LDA, PBE) | finite differences; Quantum ESPRESSO | 1e-6; stress 3e-9 Ha/Bohr^3 |
| r2SCAN forces and stress | finite differences (Richardson for forces) | 1e-7 Ha/Bohr, 1e-6 Ha/Bohr^3 |
| DFT+U energy, forces, stress (Fe 3d, F 2p) | Quantum ESPRESSO 7.5; finite differences | 2e-8 Ha/atom, 1e-8 Ha/Bohr, 4e-9 Ha/Bohr^3 |
| With symmetry against without | the same engine | 1e-8 Ha/atom, 1e-7 Ha/Bohr |
| Mixed against double precision | the same engine | 1e-8 eV/atom, 1e-6 eV/A |

r2SCAN has no end-to-end external reference here: the local Quantum ESPRESSO build has no Libxc. Its kernel
is checked against Libxc, its operators against the NumPy reference and its forces and stress against
finite differences of its own energy.

## Speed

Measured on one RTX 4000 Ada (20 GB), PBE, SCF to 1e-9 Ha/atom (see `PLAN.md`, section 9):

| System | PBE | r2SCAN |
| --- | --- | --- |
| Si, 64 atoms, Gamma point, 153 bands, 23.6k plane waves | 3.3 s | 4.5 s |
| Si, 216 atoms, Gamma point, 518 bands, 79.5k plane waves | 70 s | |
| LiF, 64 atoms, 30 Ha cutoff | 3.9 s | |
| Li, 54 atoms (metal) | 1.4 s | |
| Si, 2 atoms, 8x8x8 mesh (29 k-points) | 0.12 s | 0.22 s |
| Si, 8 atoms, Gamma point | 0.21 s | |

Double-precision matrix products are about 35 times slower than single-precision ones on this class of
card, which is why the precision schedule matters: the same 64-atom run takes 34 s in double precision
throughout and 6.2 s with complex wavefunctions. The Gamma-point rows use real wavefunctions. r2SCAN's
extra term is applied with the wavefunction and its kinetic image in the same transforms (one pair per
wavefunction at Gamma, two with k-points, instead of four with the Cartesian gradients).

## Build and test

Linux (or WSL2) with the CUDA toolkit (12.x or newer), a C++20 compiler and Python 3.12 with NumPy, SciPy,
pytest, ASE, spglib, SymPy and, for the Libxc and dispersion checks, PySCF and dftd3.

    tools/build.sh                       # libloupdft.so for sm_120 into ~/build/loupdft
    CUDA_ARCH=sm_89 tools/build.sh       # another GPU generation
    tools/collect_pseudos.sh             # copies the test pseudopotentials into ~/loupdft_pseudo
    tools/t.sh tests/                    # builds, then runs the suite

`tools/t.sh` runs pytest through this machine's GPU reservation queue (`tools/gpu.sh`); elsewhere run
pytest directly with `LOUPDFT_LIB` pointing at the library. Tests against Quantum ESPRESSO need `pw.x`
(`LOUPDFT_PW`); they are skipped without it.

## Use

```python
import numpy as np
from loupdft.system import System

a = 10.2  # Bohr
cell = 0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0.0]])
with System(cell=cell, species=["Si_ONCV_PBE-1.1.upf"], atom_species=[0, 0],
            frac=[[0, 0, 0], [0.25, 0.25, 0.25]], ecut=15.0, kmesh=(4, 4, 4), symmetry=True, xc="pbe") as s:
    result = s.scf()                      # Hartree atomic units
    derived = s.forces_and_stress()
print(result["energy"], derived["forces"], derived["stress"])
```

Through ASE (eV and Angstrom):

```python
from ase.build import bulk
from loupdft.calculator import LoupDFT

atoms = bulk("Si", "diamond", a=5.43)
atoms.calc = LoupDFT(pseudopotentials={"Si": "Si_ONCV_PBE-1.1.upf"}, ecut=400.0, kpts=(4, 4, 4), xc="r2scan")
print(atoms.get_potential_energy(), atoms.get_stress())
```

## Layout

| Layer | Folder | Holds |
| --- | --- | --- |
| L0 | `src/core` | device arena, error checks, `parallel_for` and reductions |
| L1 | `src/numerics` | FFTs, batched matrix products and factorisations, radial tables, special functions |
| L2 | `src/crystal` | lattice, symmetry, k-points, plane-wave spheres, pseudopotential data |
| L3 | `src/operators` | Ewald, Hartree, pseudopotentials, XC kernels, density, `H psi`, Hubbard shells |
| L4 | `src/solvers` | eigensolvers, occupations, mixing, the SCF loop |
| L5 | `src/derived`, `src/api` | forces, stress, the C interface |

A file includes only its own layer and lower ones (`tools/check_layers.py`). The Python side is in
`loupdft/`; `loupdft/pyref` is the NumPy reference the operator tests compare with.

## What is not built

- PAW and ultrasoft data sets (the interfaces carry overlap and per-spin coupling matrices, the physics is
  norm-conserving only).
- Orthogonalised Hubbard projectors (the atomic wavefunctions are used as they stand).
- Pruned FFTs, the randomised orthogonalisation ladder, CUDA Graphs, a device Ewald sum.
- The dielectric part of the mixing preconditioner for gapped regions (Anderson mixing with LDOS
  preconditioning for metals in long cells, or a Kerker filter, is in).
- Hybrid functionals, spin-orbit coupling, non-collinear magnetism, molecular dynamics drivers.
- A qualified treatment of core-corrected pseudopotentials with r2SCAN (the core charge enters the density
  and its gradient, the kinetic energy density is the valence one; Quantum ESPRESSO does it differently),
  and r2SCAN calculations with vacuum converged below a density error of 1e-8 (`PLAN.md`, section 8).
- Multi-GPU and MPI.

No licence has been chosen yet; until one is, the code is not licensed for redistribution.
