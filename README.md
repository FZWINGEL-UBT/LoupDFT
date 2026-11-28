# LoupDFT

A plane-wave Kohn-Sham DFT engine that keeps the whole self-consistent cycle on one GPU. C++20 and CUDA,
built layer by layer from the blueprint in `Architecture.md.txt`; every operator was checked against an
independent oracle before the layer above used it. `PLAN.md` is the build record: gates, measurements,
deviations from the blueprint and what the oracles taught.

This is research code under construction. Read "What is not built" before relying on it.

## What it computes

- Norm-conserving pseudopotentials (UPF v2), with or without a non-linear core correction. Ultrasoft data
  sets for energies, forces and stress (LDA and GGA; see "What is not built").
- Exchange-correlation: LDA (PZ81, PW92), PBE and the r2SCAN meta-GGA; kernels are generated (SymPy; r2SCAN
  by a generator that shares the functional's intermediate variables between the energy and its
  derivatives) and agree pointwise with Libxc 7.
- Spin-polarised (collinear) calculations, five smearing schemes, Monkhorst-Pack meshes reduced by the
  crystal's space group (found by the engine).
- Total (free) energy, forces and the stress tensor; D3(BJ) dispersion through simple-dftd3.
- DFT+U in Dudarev's form on an atomic shell of the pseudopotential file (per species, e.g. Fe 3d).
- Derived workflows in Python: force constants by finite differences, with only the symmetry-inequivalent
  displacements calculated (`loupdft.phonons`); elastic constants from the stress, the three cubic ones
  from one composite strain (`loupdft.elastic`); a cell that is an exact repeat of a smaller one
  calculated as the smaller one at the folded k-points (`loupdft.folding`; `fold=True` in the ASE
  calculator).
- Eigensolvers: three-block LOBPCG (default), two-block Davidson, Chebyshev-filtered subspace iteration,
  all batched over k-points and spins.
- Anderson mixing with LDOS preconditioning for metals in long cells (slabs), or a Kerker filter.
- A precision schedule: single-precision wavefunctions first, then double-precision Ritz vectors with
  single-precision search directions; convergence is declared in double precision only. Search directions
  from the diagonal of the current Hamiltonian, and in the tail only along the bands that have not
  converged. Large double-precision matrix products through cuBLAS's fixed-point emulation where the
  device's measured crossover says so.
- Real wavefunctions when the only k-point is Gamma: half the coefficients, two wavefunctions per transform,
  real matrix products (chosen automatically, with DFT+U as well; `real_gamma=0` switches it off).
- Wavefunction transforms on the slabs their plane-wave sphere occupies, with the transforms along one axis
  and the product with the potential in generated register kernels (`fft_fused`; any k-points, with the
  meta-GGA term; grids whose first length is not among the generated ones take the library transforms).
- Warm restarts: when only the atoms move, `System.set_positions` keeps the basis, the wavefunctions and a
  density (and kinetic energy density) extrapolated from the last geometries. When the cell changes a
  little, a new system takes over the old one's converged wavefunctions (`System.adopt`; the ASE
  calculator does it for changes below 0.5%), also when the change lowers the symmetry and the new cell
  needs more k-points (they are in the stars of the old ones).
- Optional starting guesses for a cold start (`start_guess`: low plane waves, atomic orbitals, or both
  with a Ritz step); off by default, because which helps depends on the material.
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

r2SCAN: seven stored references from Quantum ESPRESSO 7.5 built with Libxc (same pseudopotentials, no core
correction) agree to 7e-9 Ha/atom and 2e-8 Ha/Bohr; the kernel is checked against Libxc, the operators
against the NumPy reference, and forces and stress against finite differences of the engine's own energy.
With a core-corrected pseudopotential the two codes follow different conventions (see below).

## Speed

Measured on one RTX 4000 Ada (20 GB), SCF to 1e-9 Ha/atom from a cold start (see `PLAN.md`, section 9):

| System | PBE | r2SCAN |
| --- | --- | --- |
| Si, 64 atoms, Gamma point, 153 bands, 23.6k plane waves | 1.8 s | 1.9 s |
| Si, 216 atoms, Gamma point, 518 bands, 79.5k plane waves | 26 s | |
| LiF, 64 atoms, 30 Ha cutoff | 1.5 s | 1.7 s |
| Li, 54 atoms (metal) | 0.95 s | |
| Si, 8 atoms, 3x3x3 mesh with symmetry | | 0.42 s |
| Si, 2 atoms, 8x8x8 mesh (29 k-points) | | 0.12 s |

Against Quantum ESPRESSO 7.5 on 16 cores of a desktop CPU (Core Ultra 7 270K Plus, optimised BLAS,
Gamma-point mode), at equal force accuracy: about twice as fast on the 64-atom silicon and LiF cells and
on 216 atoms, slower on eight (`PLAN.md`, section 9: two machines, PBE, the SCF alone; QE's GPU version
and r2SCAN in QE were not timed).

Forces and stress of a converged 64-atom cell take 0.04 to 0.11 s in one request; a step along a path
(atoms moved by 0.01 Bohr) takes 1.5 s for Si64 and 1.3 s for LiF64 in PBE instead of 2.5 and 1.7 s cold.
All force constants of an 8-atom LiF cell with r2SCAN take 0.75 s (two displaced calculations instead of
48); a 216-atom cell that is 27 copies of an 8-atom motif is calculated as the motif.

Double-precision matrix products are about 35 times slower than single-precision ones on this class of
card, which is why the precision schedule matters: the 64-atom silicon run took 34 s in double precision
throughout, 6.2 s with the schedule and complex wavefunctions, 3.3 s with real ones, and 2.2 s with the
pruned and fused transforms and a single-precision Ritz solve. r2SCAN's extra term is applied with the
wavefunction and its kinetic image in the same transforms (one grid per wavefunction at Gamma, two with
k-points, instead of four with the Cartesian gradients).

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

## Si216 on a single GPU

For mixed-precision calculations at Γ, set `LDFT_SI216_ALGEBRA=3` and
`LDFT_SI216_DIRECT_GRAM=1` to reuse the conjugate search step, orthogonalize in the projected
space when it is well conditioned, and normalize the updated orbitals from one FP64 Gram matrix.
The conjugate-step reuse applies to spin-unpolarized, norm-conserving calculations.

Set `LDFT_FFT108_COOP=2` for cooperative local transforms along an FFT axis of length 108 in x.
On a 108³ grid, mode `3` also uses a shared-memory FP32 transform of each occupied y–z plane
when the device supports it. Unset these variables for a baseline comparison. The corresponding
operator test is `tests/test_gamma_real.py::test_the_cooperative_fft_on_the_108_cubed_grid`.

For a cold r²SCAN calculation of bulk Si216, the density mixer can save more time than the FFTs.
Pass a reciprocal-space Kerker screening wave number of 0.65 Bohr⁻¹ and a charge-mixing
fraction of 0.9 to the SCF call. For force comparisons use the tighter settings below.

```python
result = system.scf(mix_kerker_q0=0.65, mix_alpha=0.9, scf_rtol=1e-9, scf_etol=1e-11)
```

On Trillian's RTX A4000, two independently displaced 216-atom silicon cells each took 15
iterations with these settings and 33 with the original mixer at the same tolerances.
Setup, SCF, forces and stress together took about 29 s with screening and 76–78 s with the
original mixer. The largest force difference across the two cells was 3.6 × 10⁻⁷ eV/Å.
These measurements used 518 bands, a 15 Ha cutoff, Γ sampling, no symmetry, and FFT mode 2.
On displaced Si64 the same settings reduced 27 iterations to 14. On Si8 they increased
21 to 36, so choose them for the cell size being run. For ASE, pass the four settings in
the calculator's `scf` dictionary.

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

- PAW data sets. For ultrasoft ones: meta-GGAs, DFT+U, real wavefunctions and the mixed-precision tail
  solver (energies, forces and stress are gated against Quantum ESPRESSO on Au).
- Orthogonalised Hubbard projectors (the atomic wavefunctions are used as they stand).
- The randomised orthogonalisation ladder, CUDA Graphs, a device Ewald sum (the host sum is computed once
  per geometry); pruned transforms for the density and the stress, which still use library transforms.
- The dielectric part of the mixing preconditioner for gapped regions (Anderson mixing with LDOS
  preconditioning for metals in long cells, or a Kerker filter, is in).
- Hybrid functionals, spin-orbit coupling, non-collinear magnetism, molecular dynamics drivers.
- A qualified treatment of core-corrected pseudopotentials with r2SCAN (the core charge enters the density
  and its gradient, the kinetic energy density is the valence one; Quantum ESPRESSO does it differently),
  and r2SCAN calculations with vacuum converged below a density error of 1e-8 (`PLAN.md`, section 8).
- Multi-GPU and MPI.

No licence has been chosen yet; until one is, the code is not licensed for redistribution.
