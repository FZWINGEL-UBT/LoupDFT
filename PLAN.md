# LoupDFT build plan

The design of record is `Architecture.md.txt` (the blueprint). This file records how it is being built:
the layer map, the gates, the conventions every module shares, deviations from the blueprint with their
reasons, and the progress log. Measured and projected figures are kept apart; nothing here repeats the
blueprint's roofline projections as results.

## 1. Working rules

- Sources on `D:\Margraf\LoupDFT` (git from Git Bash, local commits only, no remote). Build and run in WSL
  under `/mnt/d/Margraf/LoupDFT`; objects and the library in `~/build/loupdft/<arch>/`.
- Every local GPU process runs through `tools/gpu.sh` (FastMACE's `local_gpu.py run` reservation).
  The local RTX 5060 Ti (`sm_120`, 16 GB) is for tests and gates only; timings are taken on the
  workstations (RTX 4000 Ada, `sm_89`), which need the owner's VPN.
- Tests first: an operator gets its oracle test before it is used by a higher layer. No SCF loop on an
  operator that has not passed its gate.
- Python for tests: `~/environments/mace_cueq_latest/bin/python`, read-only (numpy, scipy, ase, spglib,
  sympy, pytest). Nothing is installed into it.

## 2. Layer map (one-way dependencies, checked by `tools/check_layers.py`)

| Layer | Folder | Holds |
| --- | --- | --- |
| L0 | `src/core` | arena, device context, error checks, complex type, `parallel_for` / `reduce_sum` |
| L1 | `src/numerics` | FFTs (dense, pruned), GEMM dispatch and precision modes, dense eigensolver, orthogonalisation ladder, radial quadrature, Bessel and spherical-harmonic functions |
| L2 | `src/crystal` | lattice, symmetry, k-points, plane-wave spheres and the padded (k, spin, band) layout, FFT grids, pseudopotential data (UPF, PAW-XML) |
| L3 | `src/operators` | Ewald, Hartree, local and non-local pseudopotential, XC kernels, density and kinetic-energy density, `H psi` / `S psi` |
| L4 | `src/solvers` | eigensolvers, occupations, mixing, the SCF driver and its precision schedule |
| L5 | `src/derived`, `src/api` | forces, stress, the C interface, test hooks |

A file includes only its own layer and lower ones. One class per file.

## 3. Conventions

- Hartree atomic units inside the engine. Lattice vectors are the rows of `A`; reciprocal vectors the rows
  of `B = 2 pi inv(A)^T`. Fractional coordinates `x`: `r = x A`.
- Plane waves: `psi_nk(r) = Omega^(-1/2) sum_G c_nk(G) exp(i (k+G).r)`, `sum_G |c|^2 = 1`.
- Densities on the grid: `rho(r) = sum_G rho(G) exp(i G.r)`, `rho(G) = (1/N) sum_r rho(r) exp(-i G.r)`,
  so `rho(G=0) = N_e / Omega`.
- FFT boxes are `[n1][n2][n3]`, last index fastest; the Miller index `m_j` sits at `m_j mod n_j`.
- Stress: `sigma_ab = -(1/Omega) dE/d eps_ab` as in the blueprint (Track 7).
- Padded plane-wave slots hold zero coefficients and index -1 in the FFT map.
- Device code calls math functions with `double` arguments only. `sqrt(3)`, `cbrt(6)` or `pow(2, x)` with
  an integer argument resolve to host-only library overloads and return garbage on the device without
  a diagnostic (28 Nov 2026, generated XC code). The build passes `-Werror cross-execution-space-call`,
  and the XC generator folds constants and prints integers as doubles.

## 4. Gates

| Gate | Module | Oracle and bound | State |
| --- | --- | --- | --- |
| G0 | dense FFT, reductions | NumPy, 1e-13 relative | passed (tests/test_g0_core.py) |
| G0 | pruned FFT, emulated GEMM, orthogonalisation ladder | dense cuFFT, native FP64 cuBLAS / cuSOLVER | open |
| G1 | Ewald energy, forces, stress | independent NumPy sum, invariance to the splitting parameter, 1e-12 | open |
| G2 | Hartree, local pseudopotential | NumPy reference on a frozen density, 1e-11 | open |
| G3 | PBE and r2SCAN kernels | Libxc pointwise (needs the owner's yes for the download), finite differences | open |
| G4 | kinetic + non-local `H psi` | explicit dense plane-wave matrices (NumPy reference), 1e-10 | open |
| G5 | fixed-potential diagonalisation, SCF | Quantum ESPRESSO 7.5 (`~/wei-qe-7.5`), 1e-7 Ha/atom | open |
| G6 | forces, stress | central finite differences, 1e-6 Ha/Bohr and Ha/Bohr^3 | open |

## 5. Deviations from the blueprint (and why)

- **Per-operator oracle.** DFTK.jl is not installed; the per-operator oracle is a NumPy reference
  (`loupdft/pyref/`, explicit plane-wave matrices, NumPy FFTs), itself checked end to end against QE.
- **Python binding.** ctypes over the C interface for now; nanobind needs a download.
- **Pruned FFT.** cuFFTDx (MathDx) is not installed; the pruned transform is built from cuFFT batched
  1D and 2D plans over the occupied sticks.
- **Host-side control.** In the first stage the host reads eigenvalues, forms occupations and mixing
  coefficients and checks convergence; the wavefunctions, densities, potentials and projectors never
  leave the device. Removing the remaining synchronisations and CUDA Graphs belong to the performance stage.

## 6. Owner's decisions pending

- Downloads: PyPI packages (pyscf as Libxc oracle, nanobind), PseudoDojo / SG15 / JTH tables,
  optionally Julia + DFTK.jl and MathDx. Asked 28 November 2026.
- Licence of the code (blueprint: Apache-2.0 or MIT). No LICENSE file until decided.

## 7. Progress log

- 28 Nov 2026: repository, build, GPU test loop; L0 core and the dense FFT pass G0 part 1 (11 tests).
