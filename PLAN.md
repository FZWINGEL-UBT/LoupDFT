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
- Python for tests: the project's own environment `~/environments/loupdft` (uv venv, Python 3.12; numpy,
  scipy, pytest, ase, spglib, sympy, pyscf for Libxc, nanobind; frozen list in
  `~/environments/loupdft.requirements.txt`). On the workstations the tests use the NFS environment
  `mace_cueq_latest` read-only.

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
- A member function that contains a device lambda must be public (nvcc: "cannot have private or protected
  access within its class").
- Device code calls math functions with `double` arguments only. `sqrt(3)`, `cbrt(6)` or `pow(2, x)` with
  an integer argument resolve to host-only library overloads and return garbage on the device without
  a diagnostic (28 Nov 2026, generated XC code). The build passes `-Werror cross-execution-space-call`,
  and the XC generator folds constants and prints integers as doubles.

## 4. Gates

| Gate | Module | Oracle and bound | State |
| --- | --- | --- | --- |
| G0 | dense FFT, reductions | NumPy, 1e-13 relative | passed (tests/test_g0_core.py) |
| G0 | pruned FFT, emulated GEMM, orthogonalisation ladder | dense cuFFT, native FP64 cuBLAS / cuSOLVER | pruned FFT open; emulated GEMM switched and timed (section 9), no separate gate; ladder passed (tests/test_g0_ladder.py, 30 Nov): sets with log-spaced singular values up to kappa 1e14, complex and real, come out orthonormal to 1e-12 with their span kept; nearly dependent sets (kappa 1e18, a duplicate column) keep their padded rows zero; single precision passes up to kappa 1e5; repeats are bitwise identical |
| G1 | Ewald energy, forces, stress | Madelung constants and an independent NumPy sum 1e-12, invariance to the splitting parameter, finite differences | passed (tests/test_g1_ewald.py) |
| G2 | Hartree, local pseudopotential, ionic fields | NumPy reference on frozen densities: fields 1e-11, energies 1e-11, potential 1e-9 | passed (tests/test_g2_fields.py) |
| G3 | LDA (PZ, PW92) and PBE kernels | hand-written NumPy formulas and Libxc 7 (through PySCF), 200k samples per functional: energy 1e-11 relative, derivatives 1e-11 energy-weighted; grid potential is the functional derivative (finite differences) | passed (tests/test_g3_xc_points.py, tests/test_g3_libxc.py) |
| G3 | r2SCAN kernel | Libxc 7, 200k samples, polarised and unpolarised: energy 1e-10 relative, derivatives (rho, sigma, tau) 1e-9 energy-weighted (1e-11 at the 99.9% quantile); the piece for alpha_bar < 0, which Libxc never evaluates, by finite differences and continuity | passed (tests/test_g3_r2scan.py) |
| G4 | kinetic energy density, -(1/2) div (v_tau grad), r2SCAN on the grid | NumPy reference (dense matrices; Libxc on the reference grid): tau 1e-12, operator 1e-11, energies 1e-10, potentials 1e-8 | passed (tests/test_mgga.py) |
| G4 | kinetic + local + non-local `H psi`, density | explicit dense plane-wave matrices (NumPy reference), 1e-11 relative | passed (tests/test_g4_hamiltonian.py) |
| G5 | fixed-potential diagonalisation | dense `eigh` of the reference Hamiltonian, 1e-10 Ha | passed (tests/test_g5_eigensolver.py) |
| G5 | SCF free energy | Quantum ESPRESSO 7.5 (`~/wei-qe-7.5`), bound 1e-7 Ha/atom | passed for 15 cases: 9 insulators (2e-9 to 7e-9 Ha/atom), Li with four smearings (2.7e-8), spin-polarised Fe with core correction (5e-9, 8e-9), and with PBE since 29 Nov 2026 (8.3e-9; QE's spin-polarised PBE correlation rounds gamma, section 10, "PAW") (tests/test_g5_scf_qe.py) |
| G6 | forces, stress | central finite differences of the SCF free energy, 1e-6 Ha/Bohr and Ha/Bohr^3 (stress at a constant plane-wave set); QE forces and stress, 1e-6 | passed for LDA and PBE, core correction, triclinic cell, metal with smearing (16 tests, tests/test_g6_forces_stress.py); stress agrees with QE to 3e-9 Ha/Bohr^3 |
| G6 | r2SCAN forces, stress | finite differences only (the local QE has no Libxc, hence no SCAN family): forces against a Richardson-extrapolated difference quotient 1e-7 Ha/Bohr, stress 1e-6 Ha/Bohr^3 | passed: Si, LiF with core correction, triclinic Si2O2, spin-polarised Li with smearing; symmetry and mixed precision give the same state (tests/test_mgga.py) |

| G5/G6 | DFT+U (Dudarev, atomic projectors) | NumPy reference for occupations and V_U (1e-12, 1e-10); Quantum ESPRESSO 7.5 for energy, forces, stress; finite differences | passed: ferromagnetic bcc Fe and a sheared Fe2 cell (U on 3d), LiF (U on F 2p): energy 7e-9 to 1.7e-8 Ha/atom, E_U to QE's printed digits, forces 2e-9 to 1e-8 Ha/Bohr, stress 2e-9 to 4e-9 Ha/Bohr^3 (tests/test_hubbard.py) |
| G6 | D3(BJ) | simple-dftd3 itself supplies energy, forces, virial; finite differences check the wrapper's conventions | passed: forces 1e-9; stress to 1e-2 only, see section 8 (tests/test_d3.py) |
| G3 | unpolarised kernels (nspin = 1) | the general kernel at equal spin densities, 200k samples per functional: energy 1e-11 relative, derivatives 1e-9 energy-weighted; Libxc for r2SCAN; vacuum and switching points | passed (tests/test_xc_unpolarised.py) |
| G4 | two-transform meta-GGA forms: operator (psi, T psi), tau (identity with the Laplacian of the density), tau stress | the gradient forms and the dense reference, 1e-11 to 1e-12; whole calculations with either form (bulk, Li slab, O2 triplet in a box): 5e-11 Ha, 1e-8 Ha/Bohr | passed (tests/test_mgga.py) |
| G5/G6 | r2SCAN against an independent code | Quantum ESPRESSO 7.5 built with Libxc 5.2.3 by the second external review (displaced Si at two cutoffs, LiF without core correction, N2, triplet O2; commit `ece9d06`): energy 7.4e-9 Ha/atom, centred forces 1.7e-8 Ha/Bohr, stress 9e-10 Ha/Bohr^3 | passed; the records are in `tests/refs/r2scan_qe` and compared by tests/test_r2scan_qe.py (bounds 2e-8, 5e-8, 3e-9; 7 cases, mixed and double precision, with the bound on v_tau and real wavefunctions for the two molecules). The local QE has no Libxc: the records cannot be regenerated here (build and inputs: `D:/Margraf/LoupDFT-review-b4c1526/periodic`) |
| G5 | ultrasoft data sets: energy | Quantum ESPRESSO 7.5 with the same file (`Au.pz-rrkjus_aewfc.UPF`), fcc Au, 2x2x2 k-points, ecut 12.5 Ha, ecut_rho 150 Ha, cold smearing: 7.7e-9 Ha (bound 1e-7), mixed and double precision; soft plus augmentation charge = 11 electrons to 1e-9 | passed (tests/test_ultrasoft.py); forces, stress and symmetry-reduced meshes since (section 10) |
| G5/G6 | PAW data sets | Quantum ESPRESSO 7.6 with the same file (JTH 1.1 Si, PBE) and FFT grid, displaced Si2, 2x2x2 k-points, ecut 15 Ha, ecut_rho 60 Ha: energy 1.9e-8 Ha (bound 2e-7), one-centre energy 1.9e-7 Ha, forces 1.0e-8 Ha/Bohr, stress 3.7e-9 Ha/Bohr^3; D1 against central differences of the one-centre energy (LDA and PBE, one and two spins); a force against a central difference of the energy; the symmetry-reduced mesh against the full one; a warm restart against a new system; spin-polarised Fe2 (JTH 1.1 Fe, PBE, 2.6 mu_B): energy 1.6e-8 Ha, forces 3.4e-8 Ha/Bohr, stress 2.2e-8 Ha/Bohr^3 | passed (tests/test_paw.py; section 10, "PAW") |
| G5/G6 | DFT+U with ultrasoft and PAW data sets (projectors S phi) | Quantum ESPRESSO 7.6 (HUBBARD {atomic}) with the same files and FFT grids: displaced Au pair (ultrasoft, U = 0.15 Ha on 5d): energy 4e-8 Ha, E_U to QE's printed digits, forces 3e-8 Ha/Bohr, stress 1.3e-8 Ha/Bohr^3, a force against a central difference 1.3e-5 (h = 0.01 Bohr); spin-polarised Fe2 (PAW, U = 0.1 Ha on 3d): energy 1.6e-8 Ha, E_U 5e-9 Ha, forces 1.6e-8 Ha/Bohr, stress 5e-8 Ha/Bohr^3; real wavefunctions in mixed precision against complex ones in double; the symmetry-reduced mesh against the full one | passed (tests/test_ultrasoft.py, tests/test_paw.py; section 10, "DFT+U with ultrasoft and PAW data sets") |
| G5/G6 | DFT+U with orthogonalised atomic projectors (ortho-atomic) | Quantum ESPRESSO 7.6 (HUBBARD {ortho-atomic}) with the same files and FFT grids: bcc Fe, Fe2, LiF (norm-conserving), the Au pair (ultrasoft), Fe2 (PAW): energy 6e-9 to 3.9e-8 Ha, E_U 7e-10 to 2e-8 Ha, forces to 8.1e-8 Ha/Bohr, stress to 4.8e-8 Ha/Bohr^3; occupations and V_U against dense NumPy matrices (1e-10); LiF forces and stress against central differences; real wavefunctions; the reduced mesh against the full one | passed (tests/test_hubbard.py, test_ultrasoft.py, test_paw.py; section 10, "Orthogonalised atomic Hubbard projectors") |
| G5/G6 | a density cutoff of its own (ecut_rho > 4 ecut) | QE at the same ecutrho and FFT grid: Si at 10 ecut, LiF with core correction at 8 ecut: 2e-8 Ha/atom, forces and stress 1e-6 | passed (tests/test_dense_grid.py) |
| - | warm restart after a move of the atoms | a new system at the same positions: energy 5e-9 Ha, forces 2e-6 Ha/Bohr, stress 5e-8 Ha/Bohr^3 (PBE, double precision, r2SCAN, DFT+U, spin-polarised Fe2, symmetry kept and broken, ASE path) | passed (tests/test_restart.py) |
| - | real wavefunctions at Gamma | the complex path: operators 1e-12; whole calculations 2e-9 Ha, 2e-7 Ha/Bohr, 2e-8 Ha/Bohr^3 (PBE mixed and double, core correction, r2SCAN, metal, O2 triplet) | passed (tests/test_gamma_real.py) |
| - | findings of the first external review | symmetry on anisotropic meshes equals no symmetry (2e-8 Ha, 1e-7, 1e-8); build-time keys refused; Fermi level under Methfessel-Paxton | passed (tests/test_review_findings.py) |
| G5/G6 | slab z-dipole correction & external sawtooth field (`dipole_correction`, `dipole_eamp`) | NumPy `pyref` (`1e-12`); functional derivative FD (`1e-10`); QE 7.6 (`tefield+dipfield`, `.ef1` planar potential): direct non-NLCC LDA `< 1e-7 Ha/atom`, `.ef1` `< 1e-5 eV`, PBE shift `(E_dip-E_3D) < 1e-7 Ha/atom` (spin-PAW `< 5e-7`); central FD forces (`1e-6`–`1e-5`, incl. r2SCAN, US, PAW) and constant-basis stress (`1e-6`–`2e-6`) | passed (54 tests, tests/test_dipole.py; section 18) |
| G5/G6 | 2D Coulomb truncation (`coulomb_truncation="2d"`, Parry 2D Ewald, 2D + `dipole_eamp`) | Parry 2D `pyref` & eta-invariance (`1e-12`); Hartree/Vloc `pyref` (`1e-11`); QE 7.6 (`assume_isolated='2D'`): direct non-NLCC LDA `< 1e-7 Ha/atom` (USPP LDA `< 2e-7`, shift `< 1e-7`), NC PBE shift `< 1e-7 Ha/atom`, 2D stress `< 1e-6` (`sig_2D-sig_3D < 2e-7`, `4e-9`–`4.2e-8`); central FD forces & stress (`1e-6`–`2e-6`); 2D vs dipole parity (`2.6e-6`–`5.9e-6 Ha/Bohr` forces) | passed (47 tests, tests/test_coulomb_2d.py; section 18) |

Invariance gate (blueprint, silent failure 4): a calculation with symmetry equals the one without,
energy 1e-8 Ha/atom, forces 1e-7 Ha/Bohr, stress 1e-8 Ha/Bohr^3: passed for 5 cases, with the space-group
finder and the irreducible meshes checked against spglib (tests/test_symmetry.py).

## 5. Deviations from the blueprint (and why)

- **Per-operator oracle.** DFTK.jl is not installed; the per-operator oracle is a NumPy reference
  (`loupdft/pyref/`, explicit plane-wave matrices, NumPy FFTs), itself checked end to end against QE.
- **Python binding.** ctypes over the C interface for now (nanobind is installed since 28 Nov 2026; the
  switch is open).
- **Pruned FFT.** cuFFTDx (MathDx) is not installed; the pruned transform is built from cuFFT batched
  1D and 2D plans over the occupied sticks.
- **Symmetry.** The space group is found by the engine (`src/crystal/symmetry.cpp`, checked against
  spglib in the tests) instead of calling spglib's C library, which would have been a download. Only
  operations that map the FFT grid onto itself are used by default.
- **Ewald on the host.** Once per geometry, OpenMP; a device version is a performance item.
- **Orthogonalisation ladder.** The blueprint has four tiers. Three are built
  (`src/solvers/subspace.cu`, since 30 Nov):
  - Cholesky QR twice, while the first factor's diagonal ratio stays below 1e6 (1e2 in single precision).
  - MRCQR, then one Cholesky-QR pass, checked against the orthonormality error:
    - the sketch is a subsampled randomised trigonometric transform of 3 nb rows (`src/numerics/sketch.cu`, on cuFFT);
    - it runs in double precision, where the blueprint has FP32 or BF16;
    - the sketch's QR runs on the host, because cuSOLVER's geqrf in CUDA 13 asks for 768 MiB of workspace at any size (section 9).
  - A shifted Cholesky QR.

  There is no Householder tier: MRCQR passed every set of the gate, exactly dependent columns included.
  The search blocks of the LOBPCG solvers keep their own ladder:
  - Cholesky QR twice;
  - when the Gram matrix does not factorise with a safe diagonal, its eigen-decomposition in double
    precision, with dependent directions removed.
- **Mixing.** The blueprint's LDOS + dielectric stack is built (GMRES solve of (1 - chi0 v_c) y = R with
  the homogeneous medium as inner preconditioner): the LDOS term switched on automatically for metals in
  cells with reciprocal vectors below 0.6 / Bohr, the dielectric term (Resta's model, localised by the
  density) for insulators with vacuum, its permittivity from the band gap by a fitted formula rather than
  a parameter (section 9). Bulk insulators keep a Kerker filter, which took as few steps. The automatic
  damping is not built. The kinetic energy density is not mixed.
- **Lower bound on v_tau (meta-GGA).** r2SCAN's v_tau = d e_xc / d tau falls like -0.2 rho^(-1/3) at points
  of low density where the density gradient vanishes and one orbital dominates (midway between the periodic
  images of a molecule): -34 for H2 in a 16 Bohr box. There -(1/2) div ((1 + v_tau) grad) is negative and the
  Hamiltonian unbounded below on a fine grid. The engine applies max(v_tau, -0.9) (`mgga_vtau_floor`); see
  section 8. This changes the Hamiltonian only where tau is of the order 1e-9.
- **Core correction with a meta-GGA.** The model core charge enters the density and its gradient; tau is the
  valence one. The iso-orbital indicator can then be negative (the kernels have that piece). Quantum
  ESPRESSO 7.5 uses another convention (core in the gradient only, and it warns): the two codes differ by
  0.48 Ha/atom on LiF with the F core correction and agree to 6e-9 without it (second review). 65 of the
  72 PseudoDojo elements carry a core correction.
  **Decided 30 Nov 2026 (the owner left it to the build): the core's kinetic energy density goes with
  the core's density.** Wherever a core density enters rho and its gradient, tau gains the core's tau:
  the data set's own where it has one (PAW: the all-electron core's in the one-centre terms, the pseudo
  core's on the grid), and otherwise the von Weizsaecker form of the model core, tau_W[rho_c] =
  |grad rho_c|^2 / (8 rho_c). Reasons: (1) tau_W is subadditive, tau_v + tau_W[rho_c] >= tau_W[rho_v] +
  tau_W[rho_c] >= tau_W[rho_v + rho_c], so the iso-orbital indicator stays >= 0, inside the range r2SCAN
  was built for (today it goes negative near cores, and section 9 traces ReO3's large higher-order
  strain terms to exactly that region); (2) it is the same rule for norm-conserving and PAW data sets,
  which a PAW meta-GGA needs anyway; (3) QE's convention (core in the gradient only) has no such
  property and warns about itself. **Built 30 Nov 2026** (`mgga_core_tau`, on by default; 0 is QE's
  convention): the core's tau as a radial table beside the core charge (`FormFactors::tau_core`), its field
  on the grid, and its terms in the forces and the stress (the core charge's formulas with the spin-averaged
  v_tau); PAW takes the all-electron core's tau from the GIPAW core orbitals in the one-centre terms (checked
  to reproduce the all-electron core density to 1e-9) and the pseudo core's vW tau on the grid and in the
  pseudo one-centre part. A model core's tau has more high Fourier components than its charge:
  `.scratch/ctau_scan.py` finds the PseudoDojo set within about 10% of the core charge's cutoff (worst O,
  33.6 Ha), below the table's hints, but F.upf needs 29.6 Ha, Fe.pz-n-nc 50 Ha and the JTH PAW cores 43 (Si)
  to 63 Ha (Fe). Below that the series ripples below zero. **The XC kernels floor tau smoothly** at 1e-4 of
  the uniform gas's (`xc_tau_floor`: tau above t0, t0 exp(tau/t0 - 1) below, with exact derivatives): a hard
  clamp at zero made the energy rough in the positions (LiF at 20 Ha: central differences that did not settle
  as h shrank, forces 1.5e-4 Ha/Bohr off) and stalled tight SCFs; clamping the core tau alone did the same.
  With the floor, PAW Si2 meets its finite differences, and LiF at 20 Ha is within 6e-6 Ha/Bohr (exact at
  30). The core tau shifts energies substantially (LiF at 20 Ha: -31.948 -> -31.798 Ha).
  **Since 1 Dec 2026 norm-conserving species smooth the model core's tau** (`FormFactors::model_core_tau`,
  `Species::core_tau`): tau_W[rho_c] convolved with a normalised 3D Gaussian of width 0.3 Bohr
  (`kCoreTauSmoothing`), computed once per species and used by the tables, the forces, the stress and the
  warning. It stays positive and its Fourier tail falls as exp(-q^2 sigma^2 / 2), so ordinary cutoffs
  resolve it; the width does not depend on the cutoff. The three LiF r2SCAN tests that had been built with
  `mgga_core_tau = 0` (section 9) converge with the default again: LiF with U at 18 Ha 21 steps (300+
  before), and the warning no longer fires for F. Ultrasoft and PAW species keep the bare form: smoothed,
  the PAW spheres' pseudo part fell below tau_W near the nucleus, and the one-centre D1 came out 1e-3 off
  the energy's derivative (Si JTH, step-independent); bare, PAW Si2 converges at 60 Ha as before.
  No all-electron r2SCAN reference is at hand to qualify either against (the ACWF set is PBE).
- **Real wavefunctions at Gamma.** Not in the blueprint: with the single k-point Gamma the solvers work on
  half the sphere in real arithmetic (section 9).
- **Pruned and fused wavefunction transforms.** The blueprint's pruned FFT is built as: y-z transforms by
  cuFFT on the x slabs the wavefunction sphere occupies, and the transforms along x in generated register
  kernels fused with the local product (`tools/fftgen/gen_fused_x.py`, 24 line lengths from 16 to 108;
  other lengths take the dense transforms). The density and the stress still use library transforms.
- **Repeated SCF steps.** A step whose eigenvector residual exceeds five times its density error (or, in
  single precision, whose density error is within 1.5 times that precision's residual floor) is solved
  again at the same potential in double precision instead of being mixed (`eig_noise_ratio`; at most three
  in a row). See section 9 for what it buys and what it costs.
- **LOBPCG as the primary eigensolver.** The blueprint ranks block Davidson first and excludes LOBPCG from
  the primary path. Both are built (and CheFSI); measured, the three-block LOBPCG needs half of Davidson's
  H applications at a fixed potential (24 against 46 per band) and fewer SCF steps (section 8, "LOBPCG"),
  and its single-precision and mixed forms carry the precision schedule. Davidson stays an option.
- **Search directions from the Hamiltonian's diagonal.** Not in the blueprint (which names the kinetic
  preconditioner): the LOBPCG residuals are preconditioned with 1 / [eta + (d + hypot(d, eta)) / 2],
  d = T (1 + <v_tau>) + <veff> - eps_band, eta = 0.3 Ha, once the occupations are known and none is
  fractional (`precond`; seventh review), with an ultrasoft or PAW overlap as well (the kinetic and
  mean-field terms only; section 10, PAW). Section 9 has what it gains and where it does not.
- **A search block narrower than the bands.** In the double-precision tail the eigensolver searches only
  along the bands that still have something to gain (`shrink`; fourth review), and the single-precision
  solver makes its search vectors orthonormal in the small Rayleigh-Ritz problem instead of as tall
  blocks (`search_metric`; eighth review).
- **Emulated double-precision products.** cuBLAS's fixed-point emulation is switched on per product from
  a crossover measured on the device (`gemm_emulation = 3`), not globally.
- **Workflows in Python.** Not in the blueprint: force constants by finite differences reduced by the
  crystal's operations (`loupdft/phonons.py`), elastic constants from the stress (`loupdft/elastic.py`),
  and cells that repeat a smaller one calculated as the smaller one (`loupdft/folding.py`).
- **Host-side control.** In the first stage the host reads eigenvalues, forms occupations and mixing
  coefficients and checks convergence; the wavefunctions, densities, potentials and projectors never
  leave the device. Removing the remaining synchronisations and CUDA Graphs belong to the performance stage.

## 6. Owner's decisions pending

- Downloads: PyPI packages were allowed on 28 November 2026 ("Yes you can install pip") and are installed;
  the pseudopotential tables as well ("yes you can download them"): PseudoDojo NC SR 0.4 PBE standard, SG15
  ONCV 2020-02-06, JTH 1.1 PAW PBE (XML and UPF), in `~/loupdft_tables`. Still open: Julia + DFTK.jl, MathDx.
- (Decided 30 Nov.) The core convention for meta-GGAs: the core's tau goes with its density (section 5);
  built the same day (section 5).
- (Decided 30 Nov.) Licence: MIT, as LoupMD's own code (`LICENSE`, the same text and holder). Nothing
  third-party is bundled: simple-dftd3, PySCF's Libxc and spglib are imported packages.
- (Decided 30 Nov, late.) Tier 5 is not run in full: ACWF is not needed for labelling machine-learned
  potentials (section 9).
- The ACWF reference data for tier 5: allowed and downloaded on 30 Nov (the all-electron averages and the
  960 structures, from github.com/aiidateam/acwf-verification-scripts; `.scratch/acwf`, and
  `/mnt/homes/zwingel/loupdft/acwf` on the workstations).
- Libxc as an install of its own, MathDx/cuFFTDx, Julia + DFTK.jl: still unanswered ("I don't know",
  30 Nov): not installed.
- (Decided 30 Nov.) CheFSI with a PAW data set whose S is indefinite on the basis (JTH Si): the refusal
  stays; no deflation.

## 7. Progress log

- 28 Nov 2026: repository, build, GPU test loop; L0 core and the dense FFT pass G0 part 1 (11 tests).
- 28 Nov 2026: crystal layer, Ewald (G1), generated LDA / PBE kernels (G3 pointwise), grid operators (G2),
  `H psi` and density (G4), batched Cholesky QR + dense eigensolver + block Davidson (G5 fixed potential),
  occupations, Anderson mixing, SCF. First end-to-end comparison with QE: 75 tests in the suite.
  What the oracle taught (each measured, see section 8): QE's PW92 constants, QE's Simpson rule for an
  even number of points, and that QE's table interpolation is not a limit at 1e-9 Ha.
- 28 Nov 2026: analytic forces and stress (all norm-conserving terms incl. GGA and core correction), the
  constant-basis option for strained cells; G5 extended to metals and spin, G6 passed. 106 tests.
- 28 Nov 2026: Chebyshev-filtered subspace iteration; crystal symmetry (finder, irreducible meshes,
  density symmetrisation on the device, symmetrised forces and stress). 119 tests, 3 min 18 s.
- 28 Nov 2026: three-block LOBPCG (now the default) with an occupation-weighted convergence test; ASE
  calculator; switch for cuBLAS fixed-point FP64 emulation; the precision schedule (single-precision
  LOBPCG, then double-precision vectors with single-precision search directions, `LobpcgMixed`).
  129 tests, 62 s. Timings in section 9.
- 28 Nov 2026: the owner allowed PyPI installs; own Python environment with PySCF (Libxc). Libxc gate for
  LDA and PBE; r2SCAN (generated kernels, kinetic energy density, the tau term of the Hamiltonian, energy,
  forces, stress, symmetry, both precisions). 158 tests, 1 min 57 s.
- 28 Nov 2026: D3(BJ) through simple-dftd3; DFT+U (Hubbard shells as a second projector set, occupations
  mixed with the density's Anderson coefficients, energy, forces, stress, both precisions). README.
  173 tests, 2 min 22 s.
- 28 Nov 2026: LDOS-preconditioned mixing; check against too few bands; two-tier orthonormalisation of the
  LOBPCG search blocks with deflation. 177 tests, 2 min 26 s. Timings of r2SCAN and of larger cells.
- 28 Nov 2026: the 1e8 entry for removed columns replaced (it stalled SCF runs); H X of the mixed LOBPCG
  follows the potential by its difference. 177 tests, 2 min 34 s.
- 28 Nov 2026: DFT+U with space-group symmetry (symmetrised occupation matrices). 179 tests.
- 28 Nov 2026: first external review (of `aace513`). Its three correctness findings fixed with regression
  tests (`d8913fe`): symmetry operations that do not keep the k-mesh are no longer used; parameters that
  shape the system are refused after it is built (the ASE calculator had dropped a Hubbard U given in its
  scf dictionary); the Fermi level under Methfessel-Paxton smearing is the root next to the Gaussian one
  and the band guard takes the size of the top filling. Workstation scripts keep exit statuses; the QE
  cache records the pseudopotential hashes. 188 tests.
- 28 Nov 2026: r2SCAN with two transform pairs per wavefunction instead of four, and H X carried between
  SCF steps for meta-GGAs (`6e08add`); unpolarised XC kernels, tau and its stress with two transforms
  (`ece9d06`). 210 tests.
- 28 Nov 2026: warm restarts when only the atoms move (density extrapolated from the last three
  geometries), forces and stress on request, ASE calculator keeps its system (`1786f20`). 219 tests.
- 28 Nov 2026: real wavefunctions at Gamma (`cec27c9`). 231 tests.
- 28 Nov 2026: a density cutoff of its own (`baa0eeb`); ultrasoft data sets for energies: reader for
  augmentation functions given on the mesh, their transforms Q_ij(G) with Gaunt coefficients, the overlap
  S = 1 + B q B^H in the projectors and the Hamiltonian, LOBPCG for the generalised problem (S X, S W, S P
  carried like H X, H W, H P), augmentation charge in the output density, D_ij screened by the input potential
  in every SCF step. Right against QE at the first run of the test (7.7e-9 Ha on fcc Au).
- 28 Nov 2026: second external review (of `b4c1526` / `ece9d06`): its H2 convergence failure traced to
  r2SCAN's v_tau below -1 in vacuum; lower bound on v_tau. Its energy-only output evaluation, its QE + Libxc
  references as tests of this repository and the core-correction question are the next items.
- 28 Nov 2026: energy-only evaluation of the output density (`cf85275`); the second review's QE 7.5 +
  Libxc r2SCAN references as stored tests (`fc805fe`, seven cases, 7e-9 Ha/atom); batched eigensolver in
  chunks of 64 (`145eebf`); ultrasoft forces against QE (2e-6 Ha/Bohr) and finite differences (`ea3ee4b`).
- 28 Nov 2026, third external review (of `fc805fe`): projector forces by one contraction on the wavefunctions'
  own basis and a single-precision Ritz solve for real wavefunctions (`70d279a`, 249 tests); pruned
  transforms (`ead27e4`); stress from the half sphere (`0a03544`); the transforms along x in generated
  register kernels fused with the local product (`3202753`, 277 tests). Not ported: direct Gram in the
  mixed tail (2.9% in complex mode), conjugate reuse (within noise), exact repeated cells by k-mesh folding
  (a user-level recipe), real orbitals at zone-boundary k-points.
- 28 Nov 2026: warm restarts start in single precision, tau is extrapolated along the path, and SCF steps
  whose density error is the eigenvectors' are repeated instead of mixed (`d4496a4`; corrected in
  `0625135`: such a step is solved in double precision and at most three come in a row).
- 28 Nov 2026, fourth external review (of `ea3ee4b`): the six strain derivatives of the projectors in one
  reduction (`c4024f9`); fused transforms for complex wavefunctions at any k-points (`db892e7`), with the (psi, T psi)
  pair exchanged inside a warp for meta-GGAs. Not ported yet: the smaller orbital grid for density cutoffs
  above four times the wavefunction cutoff, the shrinking search block, the Ewald pair sums, tau mixing
  (wants a tau residual and metallic and vacuum cases first).
- 28 Nov 2026, fifth external review (of `3202753` / `c4024f9`): fifteen host waits removed from the
  solvers (`cd8bcae`), symmetry search with periodic atom bins (`9a7dd77`), form-factor tables with shared
  Bessel values (`a2d2d88`), forces and stress sharing their common terms, Ewald once per geometry and
  tiled force sums (`5241cd1`, 280 tests). Not ported yet: the kinetic and atomic starting guesses (to be
  selected per system: the kinetic start slowed ferromagnetic Fe), the body-centred orbital grid at the
  standard cutoff (2.3% slower on Si64 at Gamma, 7% faster on shifted-k Si8).
- 28 Nov 2026: the starting guesses as an option (`start_guess`, `68c12b2`, 313 tests) with a guard on the
  first SCF step; measured on murphy, no default change (section 9). Ewald with pair and half-G sums
  (fourth review).
- 28 Nov 2026, sixth external review (of `5241cd1` / `68c12b2`): r2SCAN through shared intermediate
  variables with a generator of this repository (`tools/xcgen/gen_r2scan.py`), the energy-only XC
  reduction, zero-weight bands left out of the density, and `System.adopt`: a system starts from the
  converged state of another cell, used by the ASE calculator for cell changes below 0.5%. Not ported:
  deferring the output energies of intermediate steps (to be measured again now that they are cheap),
  building the plane-wave basis once (19 to 25 ms of a constructor), half-precision projector products
  early in the SCF (an experiment). 319 tests at `22c53e0`.
- 28 Nov 2026: the D3 energy alone for energy-only requests (sixth review); both LOBPCG solvers end a
  solve whose residual turns up, which explains and removes the Fe failure of section 9 (a floor of the
  single-precision tolerance that follows the cutoff exists as an option and is off).
- 28 Nov 2026: a grid of their own for the wavefunctions above four times their cutoff (`dual_grid`,
  fourth review); the tail's eigenproblem for its lowest pairs only (`tail_eig`); the stress with
  ultrasoft data sets (projector term with D - eps q, augmentation term from the strain derivative of
  Omega Q_ij(G)): against QE 2e-7 Ha/Bohr^3 on fcc Au and a displaced Au pair, against the finite
  difference of the free energy at constant basis 2e-6. 327 tests at `27564ff`; first timings of Quantum
  ESPRESSO itself (section 9).
- 28 Nov 2026, late night: the search blocks' orthonormalisation by products with the inverted Cholesky
  factor, then without block copies and with the blocked factorisation of one large matrix; cuBLAS's
  fixed-point emulation chosen per product. Seventh external review (of `2d16bab`): search directions from
  the Hamiltonian's diagonal, the density symmetrised by orbits of the sphere, real-to-complex transforms
  of the density grid's fields, Hubbard shells with real wavefunctions, radial tables kept across
  systems, force constants reduced by symmetry. Fourth review's last item: the eigensolver searches only
  along the bands with something to gain (in the tail). Eighth review (of `0ec5413`): search vectors
  orthonormal in the small Rayleigh-Ritz problem, elastic constants, `adopt` through the stars of the
  source's k-points. Ninth (a study of what ten times faster would take): repeated cells calculated as
  their motif (`fold=True` in the ASE calculator). 382 tests at `4693921`. Not ported, with the reviews'
  numbers, in section 10.
- 29 Nov 2026: Quantum ESPRESSO's ortho-atomic Hubbard projectors with forces and stress (reverse mode
  through O^{-1/2}), gated against QE 7.6 for norm-conserving, ultrasoft and PAW data sets (section 10).
  456 tests. The density and tau of complex wavefunctions from the fused pruned transforms, without
  atomics (section 9: Li54 2x2x2 -13% at equal steps). 480 tests. The PAW one-centre exchange and
  correlation in single precision during the single-precision steps where double precision is slow
  (section 10: 24 against 88 ms a call on Si64), the density of real wavefunctions from the fused
  transforms (section 9: about neutral on the Ada card), the mixer's history at the precision switch
  measured (section 10). 509 tests. The PAW one-centre buffers kept between calls (Si64 PAW -5.5%), and
  the mixer's history emptied when an insulator leaves single precision on the eigenvectors' noise (Si64
  PAW mean -10% over 10 seeds, norm-conserving cells unchanged). The host's share of the one-centre
  points in half-range tasks (a double-precision call 74 -> 61 ms on Si64). The dielectric term of the
  mixing preconditioner, chosen for insulators with vacuum, its permittivity from the band gap (section
  9: H-Si(111) slabs of 8 to 16 bilayers 13 to 15 steps instead of 26 to 43 or no convergence). Several
  cells at once from host threads (`loupdft.concurrent`; small cells 8.4 -> 14.0 per second).
  Wavefunction extrapolation after moves (`restart_waves`, off by default: measured, section 9); the
  mixer's history carried across moves tried and dropped. 521 tests. Freed systems' devices kept with
  their cuFFT plans for the next system, and the plane-wave spheres in a counting sort (section 9:
  building a small system 9-15 -> 3-6 ms, small cells 13.9 -> 16.4 per second from four threads). 525
  tests. The blueprint's XL-BOMD: the density propagated along trajectories (`restart_xl`), step budgets
  (`restart_xl_steps`) in single precision without a smearing, extrapolated wavefunctions with them, a
  reset for starts gone astray (section 9: NVE Si64 2.6 times and Li54 1.9 times faster a step, drift
  within 0.1 meV/atom/ps). 535 tests. Forces over the bands with weight and with the local form
  factors once per G (Si64 20.5 -> 13.7 ms), the extrapolated wavefunctions orthonormalised once by the
  solver (XL frames Si64 0.206 -> 0.192 s).
- 30 Nov 2026: the build set against the blueprint, item by item (section 11). Work this day:
  - the MRCQR tier of the orthogonalisation ladder: a trigonometric sketch on cuFFT, the sketch's QR on
    the host, a shifted Cholesky QR as the last tier, and the G0 ladder gate (`tests/test_g0_ladder.py`);
  - the checks for silent failures 5, 6 and 10: smearing forces at 0.05 Ha, the egg-box and
    translations, bitwise repeats (`tests/test_silent_failures.py`);
  - `tools/sanitize.sh`, with the arena's checked mode for compute-sanitizer;
  - Ewald's sums made deterministic.

  Section 9 has the numbers. 572 tests (leto).

  Later that day:
  - tau mixed with the density's coefficients (`mix_tau`): AFM-II FeO with r2SCAN converges, where it
    did not before;
  - the remaining silent failures: 1 and 4 on FeO, 3 (PAW stress at 108 GPa against QE 7.6), 7 (Si216
    at 104415 plane waves, `tools/check_precision_large.py`) and 9 (heavy damping).

  Night of 30 Nov (section 9):
  - the stress-test suite, tiers 1 to 4 (`tools/stress_suite.py`): every force, stress and symmetry
    check passes; Pt(111)+CO stays above the slab gate;
  - direct minimisation (`direct_min`), the blueprint's Grassmann fallback;
  - a fixed total moment (`fixed_moment`), which allows fixed occupations with two spins;
  - CheFSI's adaptive degree (`chefsi_degree = 0`);
  - the screening GMRES restarted, with a budget of 90.

  Day of 30 Nov (section 9; commits `f920ba3` to `f407991`):
  - the night's work committed after the full suite (588 passed); tiers 2 and 3 rerun on it;
  - CheFSI under ultrasoft and PAW data sets (S^-1 by Woodbury), with real vectors at Gamma, and with its
    filter in single precision; an indefinite S (JTH Si) is detected and refused;
  - CheFSI timed against LOBPCG, up to 1000 bands (`tools/time_chefsi.py`);
  - the suite's symmetry bound for LiFePO4 corrected.

  Evening of 30 Nov (section 9), after the owner's answers (sections 5 and 6):
  - LICENSE (MIT, as LoupMD); the core's tau decided for meta-GGAs (to be built);
  - direct minimisation with DFT+U; it converges the LiFePO4 cell;
  - the Al/SiO2 superlattice in tier 3 (20 steps);
  - tier 5's driver and a first slice of the ACWF set; most of the set does not fit a 20 GiB card.

  Night of 30 Nov (section 9):
  - k-points in windows with the wavefunctions in host memory (`k_window`), approved by the owner;
  - tier 5 then stopped by the owner (ACWF is not needed for the potentials' labels): the queued run
    cancelled, the driver and 104 results kept.

## 8. Oracle notes (measured against Quantum ESPRESSO 7.5)

- **PW92 constants.** QE's `pw` / `pw_spin` use A = 0.031091, 0.015545, 0.016887 and f''(0) = 1.709921
  (Libxc's `lda_c_pw`); Libxc's PBE uses `pw_mod` (0.0310907, ...). The difference is 4e-7 Ha/atom in Si.
  Engine functionals `lda_pw_qe` and `pbe_qe` carry QE's constants for oracle runs; `lda_pw` and `pbe`
  carry Libxc's.
- **Simpson rule.** QE 7.x and DFTK integrate an even number of radial points with the end weights
  2/3, 15/12, 1, 5/12 instead of dropping the last point. Projector cut-off indices are often even
  (Li 144, F 164, Si 360). Dropping the point cost 4e-7 Ha per Li atom; the engine now uses QE's rule.
- **Table interpolation.** QE reads V_loc, the core charge and the projectors from tables (dq = 0.01)
  by 4-point interpolation; the engine uses 6 points. Emulating QE's scheme changed total energies by
  1e-9 Ha (LiF, Si), so it was removed again.
- **Energy terms.** Only the total free energy is stationary. QE's printed one-electron, Hartree and XC
  terms differ from the engine's by up to 7e-7 Ha while the totals agree to 7e-9 Ha.
- **PZ81 is discontinuous at rs = 1.** The two branches of the Perdew-Zunger 1981 correlation differ by
  3.2e-5 Ha per electron where they meet. On a grid, every point whose density crosses 3/(4 pi) = 0.2387
  shifts E_xc by a step (9e-8 Ha in Li2O at 18 Ha cutoff), so finite differences of the energy are noisy
  for systems with such densities (Li 1s, O, F), while the analytic force is the derivative between steps.
  Finite-difference tests use PW92 or PBE for those systems.
- **Net force.** QE subtracts the mean force. The engine reports the raw analytic derivative, which carries
  the grid's egg-box net force (7e-4 Ha/Bohr for LiF with core correction at 18 Ha cutoff); comparisons
  with QE remove the mean.
- **Symmetry operations off the FFT grid.** Displaced diamond has an inversion centre with translation
  (0.27, 0.27, 0.27), not a vector of the 24^3 grid. Using it removed a real egg-box net force of
  9e-7 Ha/Bohr, so "with symmetry" differed from "without" by 4e-7 Ha/Bohr. Such operations are left out
  by default (as QE does); `symmetry_all_translations` keeps them.
- **Forces need converged eigenvectors.** The free energy is second order in the eigenvector error,
  forces and the density first order. The SCF loop now asks the eigensolver for a residual below the
  density tolerance before it reports convergence.
- **Eigensolvers (H applications per band, measured 28 Nov 2026).** Fixed potential, triclinic Si2O2,
  10 Ha, residual 1e-8 from random vectors: two-block Davidson 47; CheFSI 141 / 111 / 103 at degree
  6 / 10 / 16. SCF to 1e-10 Ha: Davidson 54-71 (Si, LiF); CheFSI with one filter per SCF step 212-275 (Si)
  and about 900 (LiF, 63 SCF steps at degree 12). Unpreconditioned Chebyshev filtering pays for the wide
  plane-wave spectrum; Davidson is the default, CheFSI the option where the Rayleigh-Ritz cost rules
  (thousands of bands). A third (conjugate) block for Davidson is a candidate for the performance stage.
- **LOBPCG (28 Nov 2026).** With the conjugate block: fixed potential 24 H applications per band against
  46-47 for the two-block Davidson; SCF Si8 74 against about 200, Si2 8x8x8 34 against 51, LiF8 51
  against 67. Two things were needed: (1) the convergence test weights each band's residual with its
  occupation, otherwise the empty buffer bands hold up every SCF step (Si8 took 41 SCF steps);
  (2) W and P get unit columns and P is dropped for an iteration when the Cholesky diagonal of [W, P]
  falls below 1e-4 (3e-2 in single precision), otherwise a long fixed-potential solve blows up (residual
  1e87 seen). LOBPCG is the default.

- **Libxc screens small spin densities.** Spin-polarised PBE differed from Libxc by up to 4e-7 at 23 of
  200000 points, all with a minority density below 1e-12 (Libxc's threshold for PBE correlation). The
  comparison leaves out points with less than 1e-11 (PBE) or 1e-8 (r2SCAN) in a spin channel.
- **r2SCAN constants.** Libxc's `mgga_c_r2scan` uses the modified PW92 parametrisation,
  gamma = (1 - ln 2) / pi^2 and PBE's beta(0) = 0.06672455060314922. With the paper's rounded
  beta(0) = 0.066725 the energy is off by up to 3e-6 relative; found by taking the limits alpha_bar = 0
  (exact), alpha_bar = 1 with vanishing gradient (exact with pw_mod) and finite gradient (off until beta
  was changed). Exchange agreed at once (2e-14).
- **Libxc never evaluates alpha_bar < 0.** It clamps sigma_ss to 8 rho_s tau_s. The engine does reach
  negative alpha_bar where a core charge adds to the density of the XC term but not to tau (F in LiF);
  that piece of the switching function is tested by finite differences, and the LiF force and stress
  tests run through it.
- **Finite differences of meta-GGA quantities need care.** (1) Kernel: at reduced gradient s = 15, tau_W is
  375 tau_unif, a relative step h in the density moves alpha_bar by 270 h; the difference quotient is off
  by 1e-6 at h = 1e-6 (error proportional to h^2). (2) Forces: the central difference of the SCF energy at
  h = 2e-3 Bohr is off by 3.5e-6 Ha/Bohr for the Si2O2 cell (1.4e-5, 3.5e-6, 8.7e-7 at 4e-3, 2e-3, 1e-3);
  one Richardson step brings it to 6e-11 of the analytic force.
- **tau is not mixed.** The density goes through the Anderson mixer; each step's v_tau comes from the
  kinetic energy density of the previous step's wavefunctions (the first from tau_unif + tau_W of the
  starting density). Si converges in 12 SCF steps with PBE and with r2SCAN.

- **D3 through simple-dftd3 (28 Nov 2026).** The `dftd3` package (PyPI) gives energy, forces and virial;
  `loupdft/dispersion.py` wraps it and the ASE calculator adds it with `d3=True` (PBE and r2SCAN
  parameters). Forces meet finite differences to 1e-9 Ha/Bohr. The stress does not, and not because of
  the wrapper: the library's energy is not smooth in the strain. Along a strain scan in steps of 5e-6 the
  slope jumps by up to 8% of its value (median jump 5e-6 of it), a difference quotient differs from the
  virial by 7e-4 to 4e-3 depending on the step, the difference grows with the coordination-number radius
  (40, 80, 160 Bohr: 1e-3, 3e-3, 1.7e-2) and is unchanged by the pair radius (60 -> 400 Bohr). My first
  explanation (pairs crossing the 60 Bohr pair radius) was wrong; the measurement above replaced it.
  The test checks sign, volume factor and symmetrisation with a 1e-2 bound.

- **DFT+U (28 Nov 2026).** The first comparison with QE (ferromagnetic bcc Fe, U = 0.15 Ha on 3d) agreed
  at once: E_U = 0.09549928 Ha in both codes. Two things learned on the way:
  (1) *Some DFT+U problems do not converge in either code.* The sheared two-atom Fe cell at a smearing of
  0.01 Ha needs 288 SCF iterations in QE and more than 120 here (both reach -54.0194225 Ha); non-magnetic
  bcc Fe with that U converges in neither within 300. Scans of the weight of the occupations in the
  mixer's inner product (1 to 1e6 of 1/Omega^2), of the mixing fraction and of the eigensolver tolerance
  (0.1 to 0.001 of the density error) changed how far 120 iterations get (density error 2e-6 to 5e-8) but
  not the picture. With a smearing of 0.05 Ha the same cell takes 38 iterations here and 26 in QE; with
  U = 0.05 Ha, 23 and 18. The engine needs about 1.4 times QE's iterations on these; not pursued.
  (2) *cuBLAS wants complex double arrays aligned to 16 bytes.* A test entry that placed the wavefunctions
  216 bytes into an uploaded buffer failed with "misaligned address" in the next CUDA call. Arena
  allocations are aligned; only buffers carved by hand are at risk.
- **Space-group symmetry with U.** The occupation matrices of the irreducible k-points are completed by
  the operations, n^{a'} = (1/N) sum_s D(R_s) n^a D(R_s)^T, with the rotation matrices D of the real
  harmonics fitted on 24 directions per operation. Checked against the full mesh on LiF with F moved
  along [111] (6 operations) and on body-centred tetragonal Fe (16): energy 1e-8 Ha/atom, forces 1e-7,
  stress 1e-8, occupations 1e-7.

- **Too few bands with a smearing is a silent failure (28 Nov 2026).** A 14-layer Li slab with the default
  25 bands (21 + 4) had its highest band filled to 0.35 at a k-point; with a Kerker filter the SCF converged
  to an energy 5.2e-4 Ha above the right one (-96.494544542 against -96.495067449 with 29 bands or more),
  and with other mixers it wandered at a density error of 1e-3, which first looked like a mixing problem.
  Now: a run with a smearing fails if the highest band is filled beyond 1e-3 anywhere
  (`max_top_occupation`), and the default band count with a smearing known at construction is
  nocc + max(8, 0.4 nocc).
- **Single-precision Cholesky QR does fail in practice.** Li16 (2x2x2 bcc cells, 16 nearly degenerate
  semicore bands, 34 bands): in one k-point channel the Gram matrix of the 34 preconditioned residuals did
  not factorise, plain or with the 1e-5 shift, although every column had a sound norm. Before today that
  raised "the residual block is rank deficient" (seen once on a slab); my first change turned it into a
  silent stop of the eigensolver, after which the SCF reached a density error of 1e-15 and never declared
  convergence because the eigen-residual stayed at 3e-6 with zero iterations per step. The two-tier
  orthonormalisation removes the dependent directions instead (Li16 with a Kerker filter: 12 SCF steps).
- **LDOS mixing (28 Nov 2026), SCF steps to 1e-9 Ha / 1e-7:**

  | System | plain (alpha 0.6) | Kerker q0 = 0.8 | LDOS |
  | --- | --- | --- | --- |
  | Li slab, 8 layers + 22 Bohr vacuum | 35 | 26-29 | 19-20 |
  | Li slab, 14 layers + 22 Bohr vacuum | 51 | 28 | 19 |
  | Li16 bulk supercell | 18 | 12 | 16 |
  | Li bcc, 1 atom, 4x4x4 | 8 | 10 | 18 |
  | Fe bcc ferromagnetic, 3x3x3 | 11 | 10 | 24 |

  The local model screens too much where every reciprocal vector is large, and its density of states is
  noisy on coarse k-meshes (Li bcc: 47.6 / Ha from 4x4x4, 18.1 from 8x8x8, about 14 expected), hence the
  automatic switch by the shortest reciprocal vector. The inner GMRES needs 4 to 18 iterations with its
  Kerker-type preconditioner. Two wrong turns on the way: I blamed the inner solve's iteration limit for
  the 14-layer failure (it was the band count), and before that the eigensolver tolerance for the DFT+U
  stalls (it was the problem itself, see above).

- **A large number in a small eigenproblem costs digits (28 Nov 2026).** Columns the orthonormalisation
  removes were kept out of the Rayleigh-Ritz problem by a diagonal entry of 1e8. The dense eigensolver's
  absolute error scales with the largest entry, so the wanted eigenpairs lost eight digits whenever a
  column had been removed: SCF runs stalled for several steps at eigen-residuals of 3e-7 (Li54: 16 steps
  instead of 12; the commit `541339a` carries this), and with stricter removal Li54 did not converge in 100
  steps and Si64 took 28. The entry is now 1e3 Ha (`kDeadColumnEnergy`). Before finding it I had blamed
  the thresholds of the conjugate block, and tightened them, which made it worse.
- **H X by the change of the potential (28 Nov 2026).** Between SCF steps only the local potential changes,
  so the mixed LOBPCG adds FFT[(V_new - V_old) IFFT[X]] in single precision to its H X instead of applying
  H in double precision at every solve; the full application happens when the residual has fallen to 1/100
  of its value at the last one. Measured on the way: the inconsistency |H X (kept) - H X (exact)| three
  iterations after an exact application was 1e-6 on Si2 (residual of the occupied bands 2e-6 then), ten
  times less without the conjugate block; it sits in the empty bands, whose steps stay large. Leaked into
  the occupied bands through the Rayleigh-Ritz rotation at the start of a solve it stalled 38 of 64
  tight-tolerance tests at eigen-residuals of 1e-8 to 1e-7; taking the matrix elements from the triangle
  that uses the H x of the lower band cures that (all 64 pass). Not used with a meta-GGA or a Hubbard term.

- **r2SCAN in vacuum: v_tau below -1.** H2 (PseudoDojo), 16 Bohr box, 36 Ha, 90^3 grid, three bands: the SCF
  went to 1.5e-7 in the density in 15 steps and then to F = +41 Ha in the 16th, returned, and jumped again.
  First suspects, each ruled out by measurement: the real symmetric eigensolver introduced the same day
  (its decompositions hold to 1e-13 on the host), an inconsistent H P in the LOBPCG (carried H X, H W, H P
  equal fresh applications to 1e-14, the basis is orthonormal to 4e-15). The Rayleigh-Ritz values of one
  solve were -0.82, -6.27, -7.72 Ha against a ground state of -0.377: the operator itself has those states.
  v_tau was -34 at points with rho = 1e-10 to 1e-8 and below -1 at 80 grid points (rho up to 1e-6), all
  near the planes midway between periodic images, where grad rho = 0 and tau -> 0 (one orbital): alpha -> 0,
  the denominator tau_unif + eta tau_W is tau_unif alone, and the correlation part of v_tau is
  rho f_c'(0) (eps_c0 - eps_c1) / tau_unif ~ -0.2 rho^(-1/3). With max(v_tau, -0.9): 16 to 18 steps at the
  standard tolerances in all four combinations of precision and wavefunction type, in 16 and 20 Bohr
  boxes; the bond force equals the finite difference of the energy to 2e-5 Ha/Bohr. Still open: at a
  density tolerance of 1e-9 the SCF ends in a cycle at 3e-9 (also with the eigensolver converged to 1e-10);
  the potential's response to density changes is very large at low density. Quantum ESPRESSO's thresholds
  (rho, tau > 1e-12, sigma > 1e-24) do not remove these points either.
- **A test cell whose gap closes.** While testing restarts a Gamma-only Si8 cell at 12 Ha did not converge
  after the third move. Not the restart: the gap of that cell falls from 0.007 to 0 Ha along the path, and a
  cold start fails there as well (no smearing). Remembered because the first suspicion was the new code.
- **What a warm start saves.** The first density error after a move is 3e-3 with the density carried along
  and 3e-4 with the extrapolation, against 0.2 from atomic densities; the SCF then needs 7 to 12 steps
  instead of 11 to 19 and about half the Hamiltonian applications. In time: 1.24x on Si64, nothing on LiF64
  and Li54 with complex wavefunctions, because a warm SCF runs in the double-precision tail solver from its
  first step while a cold one spends half its steps in single precision; with real wavefunctions (cheap
  double GEMMs) 1.33x, 1.00x, 1.09x. Wavefunction extrapolation and a single-precision phase for warm starts
  are the candidates.

## 9. Performance measurements (murphy, RTX 4000 Ada, `sm_89`; 28 Nov 2026)

All runs: `tools/bench.py <system> --repeat 2`, second run reported, SCF to 1e-9 Ha/atom and a density
residual of 1e-7, PBE, under the workstation's GPU guard. Si64: 64 atoms at Gamma, 153 bands, 23.6k
plane waves, 72^3 grid. Si2 8x8x8: 29 irreducible k-points, 8 bands.

| Build / setting | Si64 | Si2 8x8x8 | Si8 |
| --- | --- | --- | --- |
| two-block Davidson, FP64 | 29-30 s | | |
| LOBPCG, FP64 | 34.0 s | 0.394 s | 0.53 s |
| LOBPCG, FP64, cuBLAS emulation eager, dynamic mantissa | 39.9 s | | |
| LOBPCG, FP64, cuBLAS emulation eager, 40 mantissa bits | 27.6 s | | |
| single-precision start, FP64 LOBPCG finish (`fc3e9e7`) | 20.7 s | 0.205 s | |
| single-precision start, mixed LOBPCG finish (`25c7112`) | 7.43 s | 0.121 s | 0.309 s |
| the same, 40-bit emulated FP64 GEMMs | 6.91 s | | |
| the same, `eig_iter=6` (15 SCF steps instead of 17) | 6.76 s | | |

The energies of all rows agree to the printed 1e-10 Ha (Si64: -251.9619959200 Ha).

Further systems with the build `92dd8d2` (the same settings; second run of two):

| System | Bands, plane waves, grid | SCF steps | Time |
| --- | --- | --- | --- |
| Si64, r2SCAN | 153, 23.6k, 72^3 | 15 | 13.4 s |
| Si2 8x8x8, r2SCAN | 8, 754, 25^3, 29 k-points | 13 | 0.33 s |
| LiF64 (30 Ha cutoff) | 192, 27.6k, 75^3 | 11 | 8.9 s |
| Li54 (metal, Kerker) | 97, 31.6k, 80^3 | 12 | 3.3 s |
| Si216 | 518, 79.5k, 108^3 | 19 | 224 s |

Build `03910eb` (H X by the potential difference, corrected deflation), the same settings:

| System | SCF steps | Time | before (`92dd8d2`) |
| --- | --- | --- | --- |
| Si64 | 16 | 6.21 s | 7.43 s |
| Si2 8x8x8 | 10 | 0.117 s | 0.121 s |
| Si8 | 17 | 0.306 s | 0.309 s |
| LiF64 | 11 | 8.24 s | 8.87 s |
| Li54 (LDOS mixing chosen automatically) | 13 | 3.37 s | 3.35 s (Kerker, 12 steps) |
| Si64, r2SCAN (no difference update with a meta-GGA) | 15 | 13.3 s | 13.4 s |
| Si216 | 20 | 211 s | 224 s (19 steps) |
| Si216, 40-bit emulated GEMMs | 20 | 125 s | |

In Si216 the double-precision non-local projection is down from 33.5 s (11 applications) to 6.1 s (2), with
2.6 s for ten single-precision potential-difference updates; the Gram terms (47.9 s), the update of X and
H X (40.3 s) and the rotations (11.1 s) are what remains in double precision.

- **r2SCAN costs FFTs.** The tau term adds three pairs of transforms per band to every H application:
  the single-precision FFT time of Si64 goes from 1.47 s to 5.33 s, the density (with tau) from 0.34 s to
  1.19 s. Everything else is unchanged.
- **Si216 is ruled by the double-precision GEMMs that are left.** Of 224 s: the two exact Gram terms of the
  mixed LOBPCG 43 s, its update of X and H X 36 s, the double-precision non-local projection (once per SCF
  step) 30 s, the rotation at each refresh 9 s; the single-precision FFTs take 20 s, single-precision
  orthonormalisation 18 s, the 1554 x 1554 dense eigenproblems 16 s. The arena holds 15.9 GiB (10.1 GiB
  high water) of the card's 20 GiB. Candidates, in order of expected gain: one Gram matrix of the updated
  block instead of the two terms (4 -> 3 double-precision GEMMs per iteration); updating H X with the
  change of the local potential instead of a full double-precision application; 40-bit emulated GEMMs.

- **40-bit emulated GEMMs on Si216** (build `541339a`, 20 SCF steps): 144 s against 241 s, the same energy
  to the printed 1e-10 Ha. The double-precision GEMMs drop from 132 s to 41 s (non-local 33.5 -> 19.5,
  Gram terms 47.9 -> 7.7, update 40.3 -> 11.1, rotation 10.1 -> 2.5). The switch stays opt-in
  (`gemm_emulation=2 gemm_mantissa_bits=40`): the fixed-potential gate asks for 1e-12 orthonormality.

- **FP64 is the bottleneck on this card.** A double-precision GEMM runs at about 0.34 TFLOP/s, a
  single-precision one at about 12 TFLOP/s (non-local projection, 512 projectors x 153 bands x 23.6k:
  88 ms against 2.5 ms). Everything that can run in single precision must.
- **Where the single-precision phase ends does not matter.** `fp32_until` = 1e-4 ... 1e-7 all give
  20.4-20.7 s with the FP64 finish: single precision stalls at a density residual of about 1e-5 by
  itself, and the stall test moves the run to double precision.
- **The mixed LOBPCG finish** keeps only X and H X in double precision (see
  `src/solvers/lobpcg_mixed.hpp`). Per iteration it needs four double-precision GEMMs of band-block size
  where the FP64 solver needs about fifty; one double-precision H application per SCF step remains.
  It also passes the fixed-potential gate from random vectors (residual 1e-10, orthonormality 1e-12).
- **Profile of the 7.43 s Si64 run:** FFTs of the single-precision H applications 1.47 s (65 calls),
  dense eigensolver 1.06 s (73 calls, 459 x 459), update of X and H X 0.75 s, double-precision non-local
  GEMM 0.70 s (8 calls), single-precision Rayleigh-Ritz 0.67 s, exact Gram terms 0.63 s,
  single-precision orthonormalisation 0.60 s, double-precision FFTs 0.45 s, density 0.34 s,
  potential 0.25 s. Next candidates: pruned FFTs, updating H X with the change of the local potential
  instead of a full double-precision application, the 3 nb dense eigenproblem.

### Second half of 28 Nov 2026 (unprofiled runs, `tools/bench.py --no-profile`, second and third of three)

SCF wall time; energies and SCF step counts are the same within each row unless noted.

| System | `03910eb` (morning) | two-transform r2SCAN, unpolarised XC (`ece9d06`) | real wavefunctions at Gamma (`cec27c9`) |
| --- | --- | --- | --- |
| Si64, PBE | 6.21 s | 6.20 s | **3.28 s** (17 steps instead of 16) |
| Si64, r2SCAN | 13.3 s | 8.29 s | **4.46 s** |
| LiF64, PBE | 8.24 s | 8.26 s | **3.88 s** (12 steps instead of 11) |
| LiF64, r2SCAN | | 11.85 s | |
| Li54, PBE | 3.37 s | 3.05 s | **1.43 s** |
| Li54, r2SCAN | | 5.03 s | |
| Si8, PBE | 0.306 s | 0.295 s | 0.205 s |
| LiF8, r2SCAN | 0.392 s | 0.284 s | 0.233 s |
| Si2 8x8x8, PBE (k-points: complex) | 0.117 s | 0.115 s | 0.115 s |
| Si2 8x8x8, r2SCAN | 0.325 s | 0.217 s | |
| Si216, PBE | 211 s | | **70.2 s** (arena high water 5.5 GiB instead of 10.2) |

Steps of the r2SCAN work on Si64 (same energy, 15 steps): gradient forms 13.31 s; operator with two
transform pairs and H X carried between SCF steps 9.28 s; unpolarised kernels, tau and its stress with two
transforms 8.29 s (forces and stress 0.82 -> 0.72 s); real wavefunctions 4.46 s.

Profile of Si64 PBE with real wavefunctions (3.28 s): dense eigensolver 0.80 s (88 calls), single-precision
FFTs 0.69 s, orthonormalisation 0.40 s, Rayleigh-Ritz GEMMs 0.39 s, the double-precision tail GEMMs
0.23 + 0.20 + 0.06 s, density 0.17 s, potential 0.17 s. Stress (0.44 s) and forces (0.21 s) run on the
expanded complex wavefunctions and are now a fifth of a single-point calculation. Si216 (70 s): Gram terms
11.3 s, single-precision FFTs 10.7 s, update of X and H X 10.0 s, orthonormalisation 8.4 s, dense
eigensolver 7.8 s.

Warm against cold along a path (`tools/bench_path.py`, 0.01 Bohr rms per coordinate and step, real
wavefunctions; setup or move plus SCF per geometry): Si64 2.87 s against 3.81 s, LiF64 3.57 s against
3.57 s, Li54 1.51 s against 1.65 s; energies within 3e-12 Ha, forces within 4e-7 Ha/Bohr of the cold start.

Found by these runs and fixed: `tools/bench_path.py si2_k8` (512 k-points without symmetry) failed with
"device arena exhausted: need 1268 MiB of 1225 MiB". cuSOLVER's batched eigensolver takes about 1.2 MiB of
device workspace per matrix of a batch whatever the matrix size (1123 kB at n = 8, 1339 kB at n = 24), so
512 k-points needed 685 MiB of scratch the estimate did not count. Batches are solved in chunks of 64 and
the estimate counts that workspace (tests/test_review_findings.py).

### Night of 28 Nov 2026: the external reviews' ports (unprofiled runs, second and third of three)

SCF wall time on murphy. Step counts are those of the first column unless noted.

| System | real wavefunctions (`cec27c9`) | single-precision Ritz (`70d279a`) | pruned transforms (`ead27e4`) | fused x transforms (`3202753`) | `5241cd1` |
| --- | --- | --- | --- | --- | --- |
| Si64, PBE | 3.28 s | 2.98 s | 2.59 s | 2.27 s | 2.25 s |
| Si64, r2SCAN | 4.46 s | 4.17 s | 3.36 s | 2.71 s | 2.70 s |
| LiF64, PBE | 3.88 s | 3.51 s | 3.00 s | 2.33 s | 2.24 s |
| LiF64, r2SCAN | | 5.71 s | 4.51 s | 3.29 s | 3.24 s |
| Li54, PBE | 1.43 s | 1.35 s | 1.11 s | 0.94 s | 0.92 s |
| Si8, PBE | 0.205 s | 0.166 s | 0.176 s (17 steps for 16) | 0.163 s | 0.152 s |
| LiF8, r2SCAN | 0.233 s | | 0.191 s | 0.184 s | 0.181 s |
| Si216, PBE | 70.2 s | 66.4 s | 61.4 s | 57.7 s | 60.6 s (21 steps for 20) |

The fused kernels in double precision as well are worth another 0.3 to 1.5% (the default); Si216 (line
length 108, more values than a thread has registers in single precision) still gains 6%.

Forces and stress of the converged state, one call:

| System | before (`ead27e4`) | stress on the half sphere (`0a03544`) | six strain derivatives (`c4024f9`) | shared terms, tiles (`5241cd1`) |
| --- | --- | --- | --- | --- |
| Si64, PBE | 0.477 s | 0.116 s | 0.08 s | 0.044 s |
| Si64, r2SCAN | 0.551 s | 0.150 s | 0.108 s | 0.078 s |
| LiF64, PBE | 0.766 s | 0.207 s | | 0.081 s |
| LiF64, r2SCAN | 0.940 s | 0.296 s | 0.229 s | 0.157 s |
| Li54, PBE | 0.458 s | 0.127 s | 0.080 s | 0.047 s |
| Si216, PBE | 12.8 s | 2.31 s | | 1.02 s |

Warm restarts along a path (`tools/bench_path.py`, 0.01 Bohr rms per coordinate and step; setup or move plus
SCF per geometry, at `c4024f9`):

| System | double precision throughout | single-precision start (default) | cold start |
| --- | --- | --- | --- |
| Si64, PBE | 2.31 s | 1.84 s | 3.44 s |
| LiF64, PBE | 2.64 s | 2.08 s | 2.39 s |
| Si64, r2SCAN | 2.66 s | 2.12 s | 4.38 s |
| Li54, PBE | 1.17 s | 0.87 s | 1.14 s |

Repeated SCF steps (`eig_noise_ratio = 5`), measured:
- Moving a two-atom silicon cell back to positions it had (the fit of the steps then reproduces the stored
  density, and the first step's density error is the wavefunctions' alone): 23 steps before (32 with
  r2SCAN, whose tau was not extrapolated then), 4 after. The noise of that first step had stayed in the
  mixer's history for its length. Along a uniform motion of the same cell with the single-precision start:
  16 to 18 steps before, 11 after (10 in double precision throughout).
- The warm steps of the 64-atom paths above are unchanged by it (1.838 against 1.839 s).
- Cold starts at the tight tolerances of the path benchmark: LiF64 PBE one step more (11 to 12, 2.40 to
  2.56 s), Si64 PBE none to two more (3.45 to 3.53 s), Si64 r2SCAN five to ten fewer (4.38 to 3.34 s). At
  the default tolerances of `tools/bench.py` nothing changes.
- It trapped one calculation before the correction: spin-polarised Fe on 27 k-points, once the fused
  complex transforms had changed the rounding. A single-precision solve ended with a larger residual than
  it began (3e-4 to 1.4e-3 in four iterations, where the dense transforms gave 3.9e-5 in two), the step was
  repeated in single precision at the same potential, and the residual rose to 3e-2 and stayed. Since then
  a repeated step is always solved in double precision. The solve regressed because it was asked for
  less than single precision resolves at a 30 Ha cutoff: per iteration 3.7e-4, 1.4e-4, 8.5e-5, then 3.3e-4
  and 1.4e-3 (asked: 6.2e-5; the next step, asked 2.3e-5, the same from 4.3e-5 up to 2.0e-3). Since then
  the single-precision tolerance is at least 3e-6 times the cutoff in Hartree (`fp32_eig_floor_per_ecut`;
  9e-5 here) and a solve ends when its residual rises by half over the iteration before. Fe then takes
  12 steps for every random start tried, with and without the repeat rule.

Complex wavefunctions (k-points), fused transforms off / in both precisions, at `68c12b2`:

| System | library transforms | fused | saved |
| --- | --- | --- | --- |
| Si2, 8x8x8 mesh, PBE | 0.114 s | 0.103 s | 10% |
| Si2, 8x8x8 mesh, r2SCAN | 0.195 s | 0.146 s | 25% |
| Si8, 2x2x2 mesh without symmetry, PBE | 0.613 s | 0.523 s | 15% |
| Si8, 2x2x2 mesh without symmetry, r2SCAN | 0.719 s | 0.615 s | 14% |
| LiF8, 2x2x2 mesh without symmetry, PBE | 0.812 s | 0.670 s | 17% |
| LiF8, 2x2x2 mesh without symmetry, r2SCAN | 1.287 s | 0.883 s | 31% |
| Si64, 2x2x1 mesh, r2SCAN | 18.5 s | 13.2 s | 29% |

Starting guesses (`start_guess`; SCF seconds and steps of cold starts at `68c12b2`). Ideal cells of
`tools/bench.py`, then the displaced cells of `tools/bench_path.py` (0.05 Bohr rms per coordinate and
step; its second and fourth geometries):

| System | 0 random | 1 kinetic | 2 atomic | 3 mixed |
| --- | --- | --- | --- | --- |
| Li54, PBE | 0.930 (11) | 1.005 (12) | 0.977 (12) | 0.877 (11) |
| Si64, PBE | 2.263 (17) | 2.305 (19) | 3.433 (33) | 2.214 (16) |
| LiF64, PBE | 2.249 (12) | 2.289 (11) | 2.355 (11) | 2.095 (11) |
| Si8, 2x2x2 mesh, PBE | 0.527 (13) | 0.576 (15) | 0.936 (32) | 0.550 (15) |
| Si216, PBE | 60.7 (21) | 127.6 (39) | 58.3 (19) | 61.9 (18) |
| Li54 displaced, PBE | 1.08, 1.19 | 1.21, 1.14 | 1.07, 1.12 | 1.12, 1.08 |
| Si64 displaced, PBE | 2.64, 3.35 | 2.55, 3.58 | 2.43, 3.59 | 2.40, 3.58 |
| LiF64 displaced, PBE | 2.47, 2.46 | 2.44, 2.36 | 2.36, 2.42 | 2.23, 2.34 |
| Si64 displaced, r2SCAN | 3.14, 3.89 | 3.37, 3.87 | 3.31, 3.91 | 3.28, 3.84 |
| LiF64 displaced, r2SCAN | 2.99, 3.16 | 3.12, 3.24 | 2.90, 3.04 | 2.97, 3.12 |

No start is better throughout, and two were much worse somewhere (atomic Gaussians on ideal silicon: 32
and 33 steps; low plane waves on Si216: 39 steps), so the default stays the random start. The mixed
start is the safest of the three (-7% to +4%). The fifth review's gain on Li54 (20 or 21 steps to 14 with
the kinetic start) does not appear here: this base converges the random start in 11 to 14 steps. The bad
cases were the single-precision solver's divergence described above, not the starts: with solves that
end when their residual turns up, the atomic start on Si8 takes 15 steps on the same GPU (not measured
again for the others).

r2SCAN through shared intermediate variables, the energy-only reduction and zero-weight bands left out of
the density (`22c53e0` against `68c12b2`, SCF):

| System | before | after |
| --- | --- | --- |
| Si64, r2SCAN | 2.70 s | 2.28 s |
| LiF64, r2SCAN | 3.24 s | 2.87 s |
| LiF8, r2SCAN, Gamma | 0.181 s | 0.123 s |
| Si2, 8x8x8 mesh, r2SCAN | 0.146 s | 0.131 s |
| Si8, 2x2x2 mesh, r2SCAN | 0.615 s | 0.580 s |
| LiF8, 2x2x2 mesh, r2SCAN | 0.883 s | 0.831 s |
| Si64, PBE | 2.245 s | 2.221 s |
| LiF64, PBE | 2.244 s | 2.205 s |

In the profile of Si64 r2SCAN the potential went from 0.249 to 0.071 s and the energies of the output
density from 0.236 to 0.037 s (16 calls each): deferring those energies to the steps that can converge,
as the sixth review proposes, would now save about 1%. A step along a path (0.01 Bohr): Si64 r2SCAN 1.82 s
warm against 2.89 s cold, LiF64 r2SCAN 2.24 s against 2.53 s. What is left in Si64 r2SCAN (2.30 s with
timers): the tail's double-precision eigenproblems 0.36 s, single-precision orthonormalisation 0.35 s, the
tail's Gram terms 0.21 s and updates 0.19 s, density 0.20 s, single-precision transforms 0.19 s,
Rayleigh-Ritz in single precision 0.13 + 0.09 s.

Switches measured at `27564ff` (SCF):

| System | `tail_eig` 0 / 2 | cutoff-scaled floor 3e-6 / off |
| --- | --- | --- |
| Si64, PBE | 2.245 / 2.226 s | 2.250 / 2.238 s |
| LiF64, PBE | 2.292 / 2.264 s | 2.289 / 2.211 s |
| Li54, PBE | 0.932 / 0.931 s | 0.932 / 0.912 s |
| Si8, PBE | 0.180 / 0.180 s | 0.180 (19 steps) / 0.156 s (16 steps) |
| Si216, PBE | 60.7 / 59.8 s (dense eigensolver 4.72 / 3.79 s) | |
| O2 in a 16 Bohr box, PBE | | 0.908 / 0.934 s |

The wavefunctions' own grid (`dual_grid` off / on) at a density cutoff of eight times the wavefunction
cutoff: Si8 r2SCAN 0.211 / 0.199 s (0.240 / 0.218 s at twelve times), Si2 on an 8x8x8 mesh r2SCAN 0.216 /
0.139 s, Si64 PBE 3.27 / 2.69 s, LiF8 on a 2x2x2 mesh r2SCAN 1.117 / 0.809 s.

### Late night of 28 Nov 2026: the seventh to ninth reviews' ports (murphy, RTX 4000 Ada)

One SCF is one sample of a trajectory: a change at rounding level moves the step count by one, which is
5 to 10% of the time and more than most switches gain (the real transforms of the density grid changed
LiF64 r2SCAN from 11 to 12 steps in one run and not in others). Switches are therefore judged by
`tools/bench_seeds.py`: every variant from the same five random starts, alternating, medians.

SCF of a cold start, seconds (single runs up to `0ec5413`, then the median of five starts):

| System | `2d16bab` | `0a25d90` | `0ec5413` | `ffb07c2` | `4693921` |
| --- | --- | --- | --- | --- | --- |
| Si64 PBE | 2.22 | 1.95 | 1.88 | 1.82 | 1.82 |
| Si64 r2SCAN | 2.27 | 2.20 | 2.07 | 2.00 | 1.92 |
| LiF64 PBE | 2.19 | 2.11 | 1.59 | 1.55 | 1.49 |
| LiF64 r2SCAN | 2.84 | 2.77 | 1.89 to 2.32 | 1.81 | 1.74 |
| Li54 PBE | 0.91 | 0.90 | 1.03 | 0.95 | 0.94 |
| Si216 PBE | 59.4 | 36.5 | 28.8 | 27.6 | 25.8 |
| O2 r2SCAN (16 Bohr box) | | 1.02 | 0.91 | 0.85 | 0.82 |

`0a25d90`: orthonormalisation by products, emulated products. `0ec5413`: search directions, orbits, real
transforms, the narrower search block of the tail. `ffb07c2`: no block copies, blocked Cholesky.
`4693921`: search vectors orthonormal in the small problem.
A step along a path (atoms moved by 0.01 Bohr; `tools/bench_path.py`): Si64 PBE 1.78 -> 1.53 s warm
(2.5 s cold), LiF64 PBE 1.95 -> 1.27 s (1.7 s cold), LiF64 r2SCAN 2.16 -> 1.58 s (2.1 s cold); a
restart now begins with the last run's occupations, so its first solve has the new search directions.

What each switch is worth (five starts, median SCF seconds at `ffb07c2`; the default first):

| System | default | `precond=0` | `shrink=0` | `rho_real_fft=0` | `precond=2` |
| --- | --- | --- | --- | --- | --- |
| Si64 PBE | 1.82 | 2.00 | 1.92 | 1.84 | 1.73 |
| Si64 r2SCAN | 2.00 | 2.11 | 2.09 | 2.00 | 1.85 |
| LiF64 PBE | 1.55 | 1.98 | 1.59 | 1.58 | 1.53 |
| LiF64 r2SCAN | 1.81 | 2.56 | 1.84 | 1.84 | 1.90 |
| Li54 PBE (perfect crystal) | 0.95 | 0.85 | 0.98 | 1.00 | |
| Si8, 3x3x3 mesh, r2SCAN | 0.417 | 0.650 | 0.444 | 0.418 | |
| LiF8, 2x2x2 mesh, r2SCAN | 0.424 | 0.545 | 0.424 | 0.427 | |
| O2 r2SCAN | 0.853 | 1.020 | 0.854 | 0.893 | |
| water r2SCAN (8 A box) | 0.172 | 0.189 | | | 0.173 |
| GaN r2SCAN, shifted 2x2x2 | 0.115 | 0.148 | | | 0.115 |
| Ar r2SCAN, 3x3x3 | 0.122 | 0.136 | | | 0.114 |
| Fe PBE, 4x4x4, two spins | 0.118 | | | | 0.095 |

- **Search directions** (`precond`): 9% on Si64, 22 to 29% on LiF64, 36% on Si8 with a mesh (11 steps
  instead of 15), 16% on O2, 22% on GaN (the seventh review's counterexample was slower by an SCF step on
  its card; here it is not). The regulariser stays at 0.3 Ha: 0.5 and 0.8 were slower almost everywhere
  (LiF64 r2SCAN 2.14 and 2.20 s, Si8 with a mesh 0.47 and 0.58 s). **It costs 12% on the perfect Li54
  crystal** (11 to 13 steps instead of 11): at Gamma its shells are closed, no occupation is fractional and
  the guard does not hold the diagonal back; a displaced Li54 has fractional occupations and keeps the
  kinetic form (path benchmark: identical times). With the diagonal from the first solve on (`precond=2`)
  silicon and iron gain another 3 to 19% and H2 in its box loses nothing (0.39 s against 0.40 s; the
  seventh review's 32 steps do not occur here), but LiF64 r2SCAN and O2 lose 5% and a displaced Li54 7 to
  24% (cold and warm steps of its path): the guard stays. Two ways of telling lithium apart were tried and
  dropped: a regulariser that follows the band's kinetic energy made single starts take 26 and 28 steps,
  and the kinetic form for bands of low kinetic energy changed nothing (this Li pseudopotential keeps the
  1s shell: 54 of the 81 occupied bands are semicore states).
- **Search vectors orthonormal in the small problem** (`search_metric`, single-precision phase; against
  the tall orthonormalisation, five starts at `4693921`): Si64 r2SCAN 2.00 -> 1.92 s, LiF64 PBE 1.55 ->
  1.48 s, LiF64 r2SCAN 1.81 -> 1.74 s, LiF8 2x2x2 0.424 -> 0.403 s, O2 0.854 -> 0.822 s, GaN 0.115 ->
  0.108 s, Si216 27.8 -> 25.8 s; Si64 PBE unchanged in the median (1.82 s; a start in five takes a step
  more, the fastest goes from 1.75 to 1.65 s). The single-precision orthonormalisation of Si64 fell from
  0.285 s to 0.114 s plus 0.044 s for the metric.
- **Narrower search block in the tail** (`shrink`): 2 to 5% on 64 atoms, 12% on Si216 (32.6 -> 28.8 s);
  in the single-precision phase as well (`shrink=2`) it costs SCF steps (Si64: 2.46 and 2.53 s).
- **Real transforms of the density grid**: 1 to 2% on 64 atoms, 4.5% on O2 in its box.
- **Orbits for the density's symmetrisation**: a 64-atom silicon cell on a 2x2x2 mesh (1536 operations)
  spent 0.69 s of 11.4 s summing over operations and now 0.6 ms; Si8 3x3x3 4%, LiF8 2x2x2 6%. The arena
  estimate no longer reserves four bytes per operation and vector.
- **Emulated double products**: the crossover measured on this card is 3.2e9 real multiplications per
  product, above every product of a 64-atom cell (those runs are unchanged to 1%); Si216 59 -> 36.5 s
  with the same energy. Forces and stress of Si216: 1.02 -> 0.36 s.
- **Blocked Cholesky and no block copies in the search blocks**: 3% (Si64 1.88 -> 1.82 s, Si216 28.6 ->
  27.6 s).
- **Hubbard shells with real wavefunctions**: LiF8 r2SCAN+U 0.167 -> 0.104 to 0.113 s, LiF64 PBE+U
  4.19 -> 1.68 s (a system with U no longer falls back to complex wavefunctions).
- **Radial tables from the process's cache**: the constructor of LiF8 20.5 -> 14.5 ms, of Si8 15.5 ->
  11.5 ms.
- **Force constants** (`loupdft/phonons.py`, displacement 0.02 Bohr, density tolerance 1e-10): LiF8 with
  r2SCAN at Gamma, 2 of 48 displacements calculated: 0.75 s against 5.94 s for all of them, the same to
  1e-8 Ha/Bohr^2; Si8 PBE on a 2x2x2 mesh, 1 of 48: 1.48 s against 30.5 s, 5e-9.

Profile of Si216 PBE at `ffb07c2` (27.6 s; 59.4 s a day earlier): single-precision orthonormalisation
4.4 s (8.3 s at `0a25d90`), the tail's double-precision updates 2.6 s and Gram terms 2.4 s
(emulated; 10.8 and 12.2 s native), single-precision Rayleigh-Ritz 2.6 s, dense eigenproblems 2.4 s,
local H 2.2 s, projectors 1.7 s, projections 1.5 s, density 1.5 s.

Against Quantum ESPRESSO (the timings of the table further down, 16 desktop cores, at equal force
accuracy): Si64 cold starts of the path benchmark now 2.1 to 2.5 s against 4.8 s, LiF64 1.63 s against
3.5 s (twice as fast on both), Si216 27.6 s against 66 s at its looser threshold.

### Against Quantum ESPRESSO itself (first timings, night of 28 Nov 2026)

Quantum ESPRESSO had only been the correctness reference. Timed now: QE 7.5, the PC's build (MPI, FFTW3),
16 MPI processes on a Core Ultra 7 270K Plus under WSL2 (8 processes: 4.2 s on Si64; 24: 61 s), cells at
Gamma with `K_POINTS gamma`, default Davidson, `mixing_beta` 0.7, symmetry on, the SCF alone (QE's
`electrons` timer). That build is linked with the reference BLAS and LAPACK, in which it spent 85% of its
time (Si64: 13.9 s; projector products 7.9 s, transforms 1.2 s); for these timings it was given OpenBLAS
0.3.29 through `LD_LIBRARY_PATH` (Si64: 3.9 s), which is the number to compare with. LoupDFT: murphy's RTX
4000 Ada, defaults, another machine. `.scratch/qe_time.py`, `.scratch/qe_force_cal.py`.

| System (PBE) | QE, `conv_thr` 2e-9 Ry per atom | QE, 1e-12 Ry | LoupDFT |
| --- | --- | --- | --- |
| Si64 | 3.93 s (14 steps, 128 bands; 3.60 s with 153 bands) | 5.39 s (24 steps) | 2.22 s (17 steps, 153 bands) |
| LiF64 | 2.21 s (7 steps, 160 bands) | 4.10 s (14 steps) | 2.21 s (12 steps, 192 bands) |
| Li54 | 1.45 s (7 steps) | 2.76 s (15 steps) | 0.91 s (11 steps) |
| Si216 | 65.9 s (14 steps, 432 bands) | | 60 s (21 steps, 518 bands) |
| Si8 | 0.10 s (8 processes) | | 0.156 s |
| Si2, 8x8x8 mesh | 0.12 s (8 pools) | | 0.103 s |

The two stopping rules are not the same thing, so the forces were calibrated on cells displaced by
0.05 Bohr per coordinate (each code against its own tightest run):

| Displaced cell | QE threshold: SCF time, force error | LoupDFT default: force error, time |
| --- | --- | --- |
| Si64 | 1.3e-7 Ry: 3.72 s, 1.7e-5 Ha/Bohr; 1e-9 Ry: 4.79 s, 2.8e-7; 1e-12 Ry: 5.79 s, 5.5e-8 | 2.8e-7 Ha/Bohr; 2.5 to 2.7 s (cold starts of the path benchmark) |
| LiF64 | 1.3e-7 Ry: 3.09 s, 1.9e-7; 1e-9 Ry: 3.49 s, 1.0e-7; 1e-12 Ry: 5.46 s, 5e-9 | 9.4e-8 Ha/Bohr; 2.4 to 2.5 s |

So at equal force accuracy LoupDFT on this GPU is 1.8 times as fast as QE on 16 cores of that CPU for
Si64 and 1.4 times for LiF64, about level on Si216 and at QE's looser thresholds, and slower on eight
atoms. The card's double-precision rate is a thirty-fifth of its single-precision rate and below that of
the 16 cores; what keeps LoupDFT ahead is the single-precision phase and the transforms. At equal force
accuracy the two take about the same number of SCF steps (Si64: 18 and 18; LiF64: 11 and 13); QE's
loose default-like threshold stops much earlier (7 steps on LiF64). Not measured: QE with r2SCAN (the local build has no Libxc; LoupDFT's r2SCAN costs 3% more
than its PBE on Si64), forces and stress in QE, QE's GPU version, a workstation CPU.

Profile of Si64 r2SCAN at `5241cd1` (2.70 s): dense eigensolver 0.36 s (40 calls, double precision, the tail),
orthonormalisation in single precision 0.35 s, potential 0.25 s and the energies of the output density
0.24 s (32 evaluations of the r2SCAN kernel on 373k points), density 0.23 s, the tail's Gram terms 0.21 s
and updates 0.19 s, single-precision transforms 0.19 s (0.76 s before pruning and fusion).

### Against Quantum ESPRESSO 7.6 on an A100 (29 Nov 2026, Colab)

Both codes on one Colab A100-SXM4-40GB (12 Cascade Lake vCPUs). QE 7.6 (tag `qe-7.6`) built with the NVIDIA
HPC SDK 25.11 (CUDA 13.0): `--with-gpu=cuda --with-cuda-cc=80 --enable-openmp --disable-parallel`; Colab's
MKL has no headers, so `make.inc` takes NVHPC's BLAS and LAPACK and QE's own FFTW for the CPU side (the GPU
work is cuFFT, cuBLAS and cuSOLVER either way; every run reports "GPU acceleration is ACTIVE"). The same
cells displaced by 0.05 Bohr per coordinate, the same pseudopotentials and cutoffs, PBE, `K_POINTS gamma`,
`mixing_beta` 0.7, QE's own band count (the occupied bands of an insulator). The fastest settings of each
were searched on the machine: QE's Davidson with 12, 4 and 1 threads and with `diago_david_ndim = 4`, PPCG
(fails at once in this build), ParO and RMM-Davidson -- Davidson with `ndim 4` won on all four cells;
LoupDFT (`92e256c`, sm_80 build): defaults, double precision throughout, the switch to double precision at
`fp32_until` 1e-3 and 1e-2, `shrink=2`, nocc + 4 and nocc + nocc/10 bands. Each code's force error is measured
against its own tight run; QE is taken at its loosest threshold whose forces are as accurate as LoupDFT's.
`.scratch/colab/a100_compare.py`, `a100_loup.py`, results in `.scratch/colab/results.txt`.

| Displaced cell | QE 7.6 GPU: `conv_thr`, SCF (whole run) | LoupDFT defaults: SCF (whole call) | LoupDFT fastest: SCF (whole call) | QE / LoupDFT |
| --- | --- | --- | --- | --- |
| Si64 | 1e-9 Ry, 1.50 s (1.92 s), 14 steps, 128 bands | 0.98 s (1.04 s), 19 steps | 140 bands: 0.86 s (0.92 s) | 1.74 (2.08) |
| LiF64 | 1e-13 Ry, 1.47 s (2.16 s), 13 steps, 160 bands | 0.66 s (0.74 s), 11 steps | the defaults | 2.23 (2.93) |
| Li54 | 1e-10 Ry, 1.59 s (2.12 s), 15 steps, 97 bands | 0.37 s (0.44 s), 12 steps | `shrink=2`: 0.36 s (0.44 s) | 4.44 (4.78) |
| Si216 | 1e-9 Ry, 11.23 s (12.71 s), 19 steps, 432 bands | 13.75 s (14.03 s), 25 steps | 475 bands: 11.96 s (12.24 s) | 0.94 (1.04) |

- The A100 does double-precision products on tensor cores at the rate of its single-precision cores (19.5
  TFLOP/s both). The single-precision phase gains it memory traffic, not arithmetic, and still pays: double
  precision throughout was slower on every cell (Si64 1.08 s, LiF64 0.88 s, Li54 0.49 s, Si216 16.3 s).
- On Si216 one SCF step costs the two codes about the same (0.55 s and 0.59 s); LoupDFT took 25 steps to
  QE's 19. An earlier switch to double precision (`fp32_until=1e-2`: 23 steps, 12.95 s) and fewer empty bands
  (475: 23 steps, 11.96 s) close most of the gap. Profile at 475 bands: single-precision local H 1.90 s,
  Rayleigh-Ritz 1.89 s, orthonormalisation 1.49 s, non-local H 1.47 s, projections 1.14 s, dense
  eigenproblems 0.92 s (double) and 0.82 s (single), the tail's updates 0.48 s and Rayleigh-Ritz blocks 0.42 s.
- The earlier run at `7eb9d51` (before the cpu-sync ports): Si64 0.96 s, LiF64 0.73 s, Li54 0.46 s, Si216 15.0 s.

### Small eigenproblems on the CPU and the other ports of the cpu-sync review (29 Nov 2026)

- **Host LAPACK** (`d308b27`, limits `dffa089`): eigenproblems (`dsyevd`, `zheevd`) and Cholesky factors with
  their inverses (`potrf` + `trtri`) of order up to `host_eig` (192) in batches of up to `host_eig_batch` (8)
  go to the CPU, through the LAPACK of the Python environment (the OpenBLAS of the SciPy or NumPy wheel,
  found at run time with `dlopen`; `LOUPDFT_LAPACK` or `set_host_lapack` names another, "none" switches it
  off), with one BLAS thread (`host_eig_threads`; threads only from order 128).
- **Random start on the GPU** (`9067203`): libstdc++'s `mt19937_64` and polar normal distribution replayed on
  the device (state snapshots every 16 twists), bit-identical in single precision and to the rounding of
  the logarithm in double.
- **Mixer in one pass** (`dffa089`): residual, history and update fused, the Gram rows cached, the 2m + 1
  products in one reduction with the sums of the separate ones (same steps and H applications as before).
- **Real-Gamma half basis taken from the full one** (`92e256c`) instead of a second enumeration.

Five starts each, murphy (median SCF seconds, host eigensolver off / on; second column at `dffa089`):

| System | `d308b27`: off / on | `dffa089`: off / on |
| --- | --- | --- |
| Si8 r2SCAN / PBE | 0.132 / 0.083, 0.143 / 0.086 | |
| LiF8 r2SCAN | 0.091 / 0.062 | |
| Si8 r2SCAN, 3x3x3 / LiF8 r2SCAN, 2x2x2 | 0.411 / 0.364, 0.401 / 0.329 | 0.397 / 0.357, 0.391 / 0.317 |
| GaN r2SCAN, Ar r2SCAN, water r2SCAN | 0.107 / 0.084, 0.112 / 0.101, 0.166 / 0.152 | 0.109 / 0.080 (GaN) |
| O2 r2SCAN, H2 r2SCAN | 0.816 / 0.788, 0.397 / 0.396 | 0.803 / 0.775 (O2) |
| Li54 PBE | 0.938 / 0.823 | 0.886 / 0.775 |
| Si64 PBE / r2SCAN | 1.815 / 1.746, 1.918 / 1.844 | 1.757 / 1.690, 1.863 / 1.787 |
| LiF64 PBE / r2SCAN | 1.484 / 1.461 | 1.413 / 1.387, 1.666 / 1.651 |
| Si216 PBE (one run) | 25.80 / 25.80 | 25.25 / 25.15 |

Limits: order 512 was slower than 192 on the 64-atom cells (Si64 PBE 1.89 s against 1.75 s), and BLAS
threads did not help there (4 and 8 threads at order 512: 1.82 and 1.80 s); 1600 rows on the CPU cost Si216
4 s. Without a batch limit Fe (4x4x4, two spins) went from 0.114 to 0.127 s and Si2 on an 8x8x8 mesh from
0.116 to 0.141 s; with 8 they stay on the GPU (unchanged). The random start on the GPU: Si64 PBE 1.734 ->
1.689 s, LiF64 r2SCAN 1.714 -> 1.645 s, Si216 25.83 -> 25.15 s. Not ported: dm_qe's smaller transform batch
(the review measured it 1.5% slower on 64 atoms).

### The number of empty bands (29 Nov 2026)

An insulator gets nocc + max(4, nocc/5) bands; QE carries none. Median SCF seconds on murphy (`92e256c`, four
to seven starts; the default first):

| System | bands: seconds |
| --- | --- |
| Si216 PBE | 518: 25.05, 476: 22.77, 490: 22.42 (436: 26.5, 448: 24.9, single runs) |
| Si64 PBE / r2SCAN | 153: 1.693 / 1.795, 141: 1.650 / 1.859, 145: 1.677 / 1.821 |
| LiF64 PBE / r2SCAN | 192: 1.388 / 1.650, 176: 1.251 / 1.918 (1.56 to 1.97), 184: 1.287 / 1.626 |
| Si8 r2SCAN, Gamma / 3x3x3 | 20: 0.077 / 0.358, 22: 0.058 / 0.238, 24: 0.057 / 0.262, 28: 0.049 / 0.244 |
| LiF8 r2SCAN, Gamma / 2x2x2 | 24: 0.059 / 0.317, 26: 0.057 / 0.328, 28: 0.054 / 0.344, 32: 0.057 / 0.413 |
| GaN r2SCAN, shifted 2x2x2 | 13: 0.080, 15: 0.086, 17: 0.090, 21: 0.104 |
| Ar, water, Si2 8x8x8 (r2SCAN) | 8 / 7 / 8: 0.097 / 0.144 / 0.109; +2: 0.094 / 0.150 / 0.135; +8: 0.102 / 0.149 / 0.174 |

On the A100: Si64 140 bands 0.86 s against 0.98 s (132: 1.03 s), LiF64 best at its 192 (164: 0.69 s, 176:
0.70 s, 192: 0.66 s), Si216 475 bands 11.96 s against 13.75 s. Si8 is a perfect cubic cell: bands 16 to 21
(counted from 0) are a six-fold level 0.71 eV above the valence band top (folded X states) and 20 bands cut
it; 22 and 28 end on complete levels, 24 cuts the next (three-fold, 2.69 eV). A block that ends inside a
degenerate level converges slowly; the rule cannot see the spectrum when it sets the bands (open item).
With the solver changes below (`c3eaf0a`, murphy, five starts) nocc + nocc/8 gave Si64 PBE 1.519 against
1.498 s, Si64 r2SCAN 1.650 against 1.673 s, LiF64 PBE 1.223 against 1.311 s, LiF64 r2SCAN 1.901 against
1.590 s, Si216 PBE (486 bands, three starts) 20.89 against 23.33 s: the gains are on Si216 alone and LiF64
r2SCAN loses 20%, so the rule stays.

### Si216 review: the solver's search step and Gram matrix (29 Nov 2026, `c3eaf0a`)

The external review of Si216 r2SCAN on Trillian's RTX A4000 (branch `codex/si216-r2scan-trillian`,
`e95dfbe`; 60.0 -> 53.0 s for energy, forces and stress) changed the subspace work and the FFTs. Ported:
- `conj_reuse` (both LOBPCGs): the new X is X c_x + P', P' = W c_w + P c_p the new conjugate block, instead of
  a product with all three blocks: saves the W and P products with X's rows.
- `tail_metric` (mixed tail): the search vectors whitened in the small problem (the single-precision
  solver's search metric: U with (V U)^H (V U) = 1, the projected matrix transformed by U, the coefficients
  back) instead of orthonormalised as tall blocks; the tall blocks stay the fallback.
- `tail_gram` (mixed tail, 1): the new block's Gram matrix from the new vectors themselves (one double
  product) instead of X^H T and T^H T (two); its inverse Cholesky factor applied in single precision as
  Y + Y_s (R^-1 - 1) while |R^-1 - 1|^2 <= 1e-10, otherwise by two double products.

Five starts, murphy, median SCF seconds, all three on / all off / each one off:

| System | on | off | `conj_reuse=0` | `tail_metric=0` | `tail_gram=0` |
| --- | --- | --- | --- | --- | --- |
| Si64 PBE | 1.484 | 1.685 | 1.550 | 1.506 | 1.580 |
| Si64 r2SCAN | 1.668 | 1.785 | 1.666 | 1.685 | 1.762 |
| LiF64 PBE / r2SCAN | 1.309 / 1.588 | 1.385 / 1.642 | 1.317 / 1.589 | 1.327 / 1.593 | 1.362 / 1.632 |
| Li54 PBE | 0.814 | 0.779 | 0.754 | 0.817 | 0.837 |
| O2 r2SCAN | 0.644 | 0.775 | 0.647 | 0.652 | 0.764 |
| Si8 r2SCAN, Gamma / 3x3x3 | 0.074 / 0.324 | 0.077 / 0.355 | 0.071 / 0.316 | 0.076 / 0.322 | 0.076 / 0.355 |
| Fe PBE | 0.101 | 0.108 | 0.106 | 0.101 | 0.102 |
| Si216 PBE (three starts) | 23.33 | 25.20 | | | |

Steps and H applications are unchanged except on Li54, where one start of five took 28 steps with
`conj_reuse` on; locally the same system took 27 steps on start 2 with it off and 13 with it on (the
others 11 or 12 either way): Li54's SCF path is chaotic in the start, not harmed by the switch. All three
stay on. Not ported: the review's FFT108 y-z plane kernel in shared memory (its mode 3; one force component
1.2e-6 eV/A over its target); its x transform split across lanes is generalised below.

### Automatic Kerker filter for bulk insulators (29 Nov 2026, `5d09f0d`)

The next external review (branch `codex/si216-screened-scf`, `732b16b`, Trillian's RTX A4000) cut Si216
r2SCAN from 24 to 12 SCF steps (53.1 -> 22.7 s; at scf_rtol 1e-9, scf_etol 1e-11 33 -> 15 steps, 75.7 -> 29.4
s, displaced atoms 77.9 -> 29.6 s) with the mixer's Kerker filter, q0 = 0.65 / Bohr and alpha 0.9, and kept it
as a recipe because Si8 went from 21 to 36 steps. Silicon screens long wavelengths almost like a metal (eps
11.7): with the plain step the charge residual's longest waves swing, more so the longer the cell, and
G^2 / (G^2 + q0^2) is 0.18 at Si216's shortest reciprocal vector (0.31 / Bohr), close to 1 / eps. The engine
now chooses: with fixed occupations, a shortest reciprocal vector below 0.45 / Bohr (cells longer than about
14 Bohr in every direction; Si8's cube has 0.61 and keeps the plain step) and less than 2% of the grid points
below 1e-4 e/Bohr^3 in the starting density (vacuum: molecules, slabs and water in a box keep the plain step;
water would go from 13 to 19 steps), the filter takes q0 = 0.65 and alpha 0.9; otherwise alpha 0.6 without
the filter as before. Smearing keeps its LDOS screening. Explicit `mix_kerker_q0` or `mix_alpha` win, and the
SCF result reports the values used (`mix_kerker_q0`, `mix_alpha`).

Murphy, `b2e4cf9`, median SCF seconds (steps), five starts unless said:

| System | automatic | before (no filter, alpha 0.6) |
| --- | --- | --- |
| Si64 PBE / r2SCAN | 0.908 (11) / 1.038 (10) | 1.487 (16.6) / 1.671 (16) |
| Si64 PBE / r2SCAN, atoms displaced by 0.12 Bohr | 0.919 (11) / 1.039 (11) | 1.990 (20.6) / 1.935 (19) |
| Si216 PBE, three starts | 11.12 (11) | 22.65 (19) |
| Si216 r2SCAN, displaced by 0.12 Bohr, two starts | 13.23 (11) | 33.59 (23.5) |
| LiF64 PBE / r2SCAN | 1.346 (11) / 1.688 (11) | 1.307 (11) / 1.582 (11.4) |
| GaN PBE, water PBE (filter not chosen) | 0.077 (12), 0.147 (13) | the same |

LiF (eps 1.9) gains no step and on murphy runs 3% (PBE) and 7% (r2SCAN) slower per step; q0 = 0.3 with alpha
0.9 or q0 = 0.65 with alpha 0.6 are no better (1.82 and 1.96 s). Locally both mixers take the same numbers of
steps and single-precision steps on LiF64 (PBE 11 and 6 either way, r2SCAN 11 and 6 against 12 and 7), so the
difference is in the cost of the steps, not their number (to be profiled). A displaced Si8 cell (numpy seed
703) failed to converge with either mixer: its highest occupied and lowest empty bands are 1 meV apart, which
fixed occupations cannot settle; the SCF result now has the band gap (`gap`), and a failed SCF whose gap is
below 0.1 eV warns that it needs a smearing (`b128a2a`). The profiles of one LiF64 r2SCAN run each (r19)
read 1.73 s with the filter and 1.97 s without (11 and 12 steps): the per-step difference of the five-start
medians is not in the steps' own costs and is left as the noise of the comparison.

### x transforms split across lanes (29 Nov 2026, `5d09f0d`, `b2e4cf9`)

The Si216 review's 108-point x transform, which splits each line over lanes, is generalised by the
generator (`tools/fftgen/gen_fused_x.py`): for every even length from 40, q = 4 lanes per line when 4
divides it (else 2), the first radix-q stage across the lane groups by warp shuffles, the rest of the line
in each lane's registers, the twiddles from tables in global memory in the kernel's precision (constant
memory serialised the lanes' different addresses). `fft_coop`: 0 never, 1 (default) single precision from
80 points and double from 48, 2 every such length. Murphy, `b2e4cf9`, median SCF seconds, 0 / 1 / 2: Si64
PBE 0.911 / 0.913 / 0.921 (five starts), Si64 r2SCAN 1.038 / 1.044 / 1.059, O2 r2SCAN 0.644 / 0.652 / 0.645,
Si216 PBE 11.378 / 11.141 / 11.130 (three), Si216 r2SCAN 11.962 / 11.370 (two): -2% and -5% on the 108
grid, neutral on 72-point grids, mode 2 no better.

### The mixed tail without tall double-precision products (29 Nov 2026)

Si216 PBE's tail (murphy, `b2e4cf9`, 11.0 s): the direct update 1.52 s, of it X c and H X c 0.71 s and the
Gram matrix 0.45 s (double products, emulated on integer tensor cores where large); the rotation after H X
0.34 s; the hand-over's orthonormalisation 0.39 s. Near convergence c is the unit matrix up to small entries,
apart from rotations inside degenerate levels:
- `tail_rot` (`fad4a3b`, `9a5c4e8`): c = B + E, B block-diagonal on contiguous ranges of bands that hold
  every entry above 1e-3 (blocks of at most 32 bands, otherwise the double products), applied in double by a
  kernel, E in one single-precision product (an error of 6e-8 per unit of E, below that of the step T, held
  in single precision); 1 the update, 2 also the rotation after H X.
- `tail_gram=2` (`9a5c4e8`): after a solve's first update (exact, which restores orthonormality), the Gram
  matrix of Y = X c + T assembled as c^H c + c^H F + F^H c + T^H T from small double products, F = X_s^H T
  (already formed for the direction) and T^H T in single precision, while the converged bands' steps are at
  most 1e-3 long; the Cholesky factor's leading block, which normalises the converged bands, sees only their
  errors.
- `tail_ortho` (`3ec7c38`, default 1): the handed-over block orthonormalised by its double Gram matrix and
  X + X_s (R^-1 - 1) in single precision while R^-1 - 1 is small, instead of two Cholesky QR passes with
  triangular solves at the FP64 rate.

tail_rot = 0 / 1, murphy, `fad4a3b`, median SCF seconds, five starts: Si64 PBE 0.910 / 0.837, r2SCAN 1.043 /
0.970, displaced PBE 0.919 / 0.856, LiF64 PBE 1.347 / 1.252, r2SCAN 1.690 / 1.594, Li54 0.817 / 0.774, Si8
3x3x3 r2SCAN 0.321 / 0.304, O2 r2SCAN, Fe, GaN r2SCAN unchanged (0.645, 0.101, 0.076), Si216 PBE 11.130 /
10.600 (three starts), Si216 r2SCAN displaced 13.235 / 12.709 (two). Steps and H applications unchanged.

All of them, murphy, `9a5c4e8`, median SCF seconds (five starts; Si216 three and two), steps unchanged:

| System | before | tail_rot=1 | tail_rot=2 | tail_gram=2 | both 2 (now the defaults) |
| --- | --- | --- | --- | --- | --- |
| Si64 PBE / r2SCAN | 0.911 / 1.043 | 0.844 / 0.969 | 0.807 / 0.939 | 0.885 / 1.015 | 0.781 / 0.911 |
| Si64 PBE displaced | 0.921 | 0.857 | 0.826 | 0.898 | 0.802 |
| LiF64 PBE / r2SCAN | 1.350 / 1.694 | 1.253 / 1.595 | 1.227 / 1.553 | 1.324 / 1.667 | 1.205 / 1.528 |
| O2 r2SCAN | 0.645 | 0.645 | 0.645 | 0.565 | 0.565 |
| Si8 r2SCAN 3x3x3 | 0.323 | 0.305 | 0.308 | 0.301 | 0.280 |
| Li54 PBE | 0.817 | 0.774 | 0.748 | 0.809 | 0.740 |
| Fe, GaN r2SCAN, water | 0.102, 0.076, 0.147 | | | | 0.100, 0.077, 0.145 |
| Si216 PBE | 11.129 | | 10.472 | | 10.312 |
| Si216 r2SCAN / displaced | 11.345 / 13.264 | | | | 10.687 / 12.307 |

Energies agree to 2e-10 Ha. Si216 PBE's profile now (10.19 s): single-precision Rayleigh-Ritz 1.28 s,
projector products in single precision 0.91 s, the tail's dense eigensolver (double) 0.85 s, the direct
update 0.82 s, density 0.81 s, transforms in single precision 0.79 s, projections out of X 0.76 s, the
search metric 0.62 s, the single-precision dense eigensolver 0.53 s, two full double-precision H X at the
tail's start 0.78 s (transforms 0.48 s, projectors 0.30 s), the hand-over's orthonormalisation 0.39 s
(`tail_ortho`, since).

### tail_gram=2 made exact beyond nconv; back to tail_gram=1 (29 Nov 2026)

tests/test_g5_eigensolver.py failed 4 of 4 at `f5056f0`: the assembled Gram matrix's guard watched only the
bands that must converge, and the two buffer bands' steps of 1e-2 left 1e-7 in the block's orthogonality,
which held the converged bands' residuals up (triclinic SiO: residual 1 after 111 iterations). `930fc8f`:
the columns of the bands beyond nconv come from Y^H Y_rest exactly, and a solve that assembled any Gram
matrix restores X^H X = 1 once at its end. Full suite on murphy: 421 passed.

Known limit, written into the test: a buffer band's eigenvalue is a Rayleigh quotient with the solver's own
H X, which nothing refreshes for that band. When the search metric refuses a nearly parallel W and P of a
slow band (scaled Cholesky diagonal below 0.07), the tall single-precision fallback (P - W (W^H P)) cancels
and leaves up to 1e-9 in that band's H X, so its reported value can sit 5.6e-10 below the exact eigenvalue
(SiO's top band at Gamma); the vector's quotient with an exact H X stays above it (four seeds). The bound
on buffer bands is -2e-9 now. Not tried: dropping near-dependent P columns instead of the tall fallback.

r22, leeloo (RTX 4000 Ada), `930fc8f`, median SCF seconds, tail_gram=1 / 2 (five starts; Si216 three and
two), steps and H applications equal: Si64 PBE 0.782 / 0.775, r2SCAN 0.900 / 0.891, displaced 0.724 /
0.736, LiF64 PBE 1.175 / 1.184, r2SCAN 1.498 / 1.493, Li54 0.719 / 0.726, Si8 3x3x3 r2SCAN 0.299 / 0.313,
O2 r2SCAN 0.616 / 0.660, Si216 PBE 9.811 / 10.176, r2SCAN 10.164 / 10.494. With the rest exact, the
assembled matrix no longer pays: `6afb0ce` makes tail_gram=1 the default again (tail_rot=2, tail_ortho=1
stay). README's speed table is these medians.

### A100 against Quantum ESPRESSO 7.6 (Colab, 29 Nov 2026)

A100-SXM4-40GB, 12 CPU cores; QE 7.6 built for the GPU with NVHPC 25.11 (CUDA 13.0, cc 8.0); LoupDFT
`f5056f0` (tail_gram=2) for sm_80. Displaced cells, the same pseudopotentials, each code's error measured
against its own tight run; QE's fastest mixing and conv_thr reaching LoupDFT's force error; LoupDFT's
fastest of its switches:

| System | LoupDFT SCF (settings) | QE SCF (settings) | SCF ratio | whole call ratio |
| --- | --- | --- | --- | --- |
| Si64 PBE | 0.43 s (fft_coop=2; default the same) | 1.32 s (TF, beta 0.7, 1e-10) | 3.09 | 3.57 |
| LiF64 PBE | 0.63 s (mix_kerker_q0=0 mix_alpha=0.6) | 1.54 s (plain, beta 0.4, 1e-13) | 2.46 | 3.13 |
| Li54 PBE | 0.34 s (defaults within 1%) | 1.21 s (local-TF, beta 0.7, 1e-11) | 3.52 | 4.03 |
| Si216 PBE | 4.14 s (nbands=486) | 8.06 s (local-TF, beta 0.7, 1e-9) | 1.95 | 2.15 |

(Si216 row: the re-run at `6afb0ce`, the same 4.14 s; its tight run converged in 16 steps, force error
1.9e-7. At `f5056f0` that tight run had stopped at the 200-step limit.) At the defaults: LiF64 0.74 s
(1.83), Si216 5.84 s (1.37). The displaced Si216 cell takes 17 steps at the defaults (6 in single
precision), and 10 with nbands=486, in double precision throughout, or with fp32_until=1e-2 (4.46 s); the
ideal cell takes 11 at the defaults on the A100 as on the Ada cards (verbose trace, 29 Nov 2026). So the
displaced cell's double-precision steps after the hand-over are where the time goes; whether the Ada
cards behave the same on that cell is not measured yet.

### The QE oracle is 7.6 (29 Nov 2026)

`loupdft/qe.py` runs Quantum ESPRESSO 7.6 (released 9 Jul 2026, the newest; ~/qe-7.6, built like the 7.5
before it: MPI, OpenMP, FFTW, no Libxc). Cache keys hold the version (7.5's entries keep their old keys;
LOUPDFT_QE_VERSION=7.5 serves them), and a run checks the version pw.x prints. All 42 cached inputs re-run
with 7.6 agree with 7.5 to its printed digits (energies equal, forces equal but 5e-9 Ha/Bohr on one LiF
case and 3.5e-8 on an Fe run that converged in 262 instead of 288 steps); the 65 QE tests pass on the 7.6
entries. 7.6's fixes that touch this project: the meta-GGA stress (broken before 7.6) and NLCC for
norm-conserving meta-GGA data sets (new). The r2SCAN records (tests/refs/r2scan_qe) stay the review's 7.5 +
Libxc 5.2.3: the local build has no Libxc. The PAW sources the spec was read from (paw_onecenter,
paw_init, paw_symmetry, radial grids, Simpson) are unchanged in 7.6; the mixing type only moved from
scf_mod to mix_rho.

### The density of complex wavefunctions from the fused transforms (29 Nov 2026)

The density of k-point systems still took full library transforms of every wavefunction: Li54 2x2x2
spent 2.77 s of 11.3 s there (30 calls: 15 densities and 15 LDOS densities of the preconditioner). Now
it takes the H's pruned path: `WaveFft::to_slabs` (y-z transforms of the occupied slabs |m_x| <= mx) and
an inverse-only x transform in registers per line (`fused_x_inv_<n>`, `coop_x_inv_<n>`, generated)
whose per-sample functor adds w |psi|^2 in double precision. With the meta-GGA term the chunk holds the
pairs (psi, T psi) as for the H, the psi lane of a (y, z) adds w |psi|^2 to rho and its partner lane
w Re(psi^* T psi) to tau after one warp shuffle (`fused_x_density_pair`, one thread per line). Only the
wavefunctions whose weight is not exactly zero are transformed (`to_slabs` takes a selection list): the
empty bands of insulators, the deep or far-off states of the LDOS weights. No atomics: the grids of a
chunk go to up to 8 partial densities (about 64 Ki lines in flight; the partials are the arena's
scratch, the first is rho itself), each (partial, y, z) line owned by one thread that adds its grids in
order, and the partials are summed in a fixed order: the same density bit for bit from run to run (gated,
as is agreement with the library transforms for all 24 generated lengths: 1e-13 in double, 1e-5 in
single precision, rho and tau, with zero and negative weights). The gradient form of tau
(`set_tau_form(false)`) and grids without a generated length keep the library transforms.

Murphy, A/B against `2afb1df` on one host, fresh caches. One seed, three runs: Li54 2x2x2 SCF
11.15-11.22 -> 9.68-9.75 s at the same 15 steps, density 2.77 -> 1.66 s (si8 3x3x3 density 14.1 ->
8.4 ms per 12 calls, lif8 19.8 -> 11.3 ms, fe 7.3 -> 6.1 ms). That seed took one step more on si8 3x3x3
and fe and one fewer on lif8 2x2x2 (FFT batch sizes 7, 33 and 100 move fe between 11 and 12 steps in
both trees): medians of 9 seeds (`tools/bench_seeds.py`), A -> B: si8 3x3x3 0.297 -> 0.286 s (11.8 steps
both), fe 0.100 -> 0.098, lif8 3x3x3 0.216 -> 0.211, si8 r2SCAN 0.301 -> 0.285, lif8 r2SCAN 0.284 ->
0.262 s (11.0 steps both); Li54 over 3 seeds 11.24 -> 10.82 s (15.7 and 16.3 steps).

The density of real wavefunctions (Gamma) takes the same path (29 Nov 2026, evening): `to_real_gamma`'s
y-z transforms alone, then `fused_x_density_gamma`, whose functor adds wa psi_a^2 + wb psi_b^2 of a grid
psi_a + i psi_b, or wa psi^2 to rho and wa psi (T psi) to tau of a grid psi + i T psi; partials and fixed
order as above (gated for all 24 lengths, both precisions, zero, one-sided and negative weights). On the
Ada card it is about neutral (leeloo, two alternations of each tree, medians of three): Si64 ONCV PBE
density 53 -> 49 ms per 10 calls, Si216 794 -> 785 ms per 11 calls, Si64 r2SCAN 121 -> 123 ms; the SCF
times equal (0.74 / 0.72, 9.9-10.0, 0.91-0.92 s). In double precision the 108-point line transforms are
bound by the 1/64-rate double arithmetic: about 0.14 ms per grid for Si216, as much as the memory traffic
the fusion saves (cuFFT's transform along x does the same arithmetic). The gain is in the single-precision
steps and on cards with fast double precision (A100: not measured yet).

### The dielectric model of the mixing (29 Nov 2026, night)

The blueprint's second preconditioning term, for gapped regions: Resta's model of a semiconductor in DFTK's
form, chi0 V = w - L <w> / <L> with w = sqrt(L) K sqrt(L) V and K(G) = -(eps - 1) kTF^2 G^2 / (4 pi (kTF^2 +
(eps - 1) G^2)), so that 1 - chi0 v_c tends to eps at long wavelengths and to 1 at short ones. The second
term is mine: DFTK's sqrt(L) K sqrt(L) moves charge wherever L varies (the gate found the step's G = 0
coefficient changed by 3% of the residual's norm), and the step must keep the cell's charge. L = rho / (rho +
1e-3) from each step's input density says where the material is; the term joins the LDOS one in the same
GMRES solve, whose right preconditioner is the homogeneous medium of mean D and mean L. With L = 1 the step
is diagonal, alpha (kTF^2 + (eps - 1) G^2) / (eps kTF^2 + (eps - 1) G^2): the Kerker filter is its limit eps
-> infinity. Gates: the solve against a NumPy application of the operator (1e-9, with and without an LDOS),
the uniform model against the diagonal formula (both the GMRES path and the mixer's step).

Automatic (`mix_diel_eps < 0`, the default): fixed occupations, a reciprocal vector shorter than 0.45 / Bohr,
vacuum (2% of the starting density's points below 1e-4), and material that spans the cell along some axis
(every lattice plane of the grid along it holds at least a quarter of the mean plane's electrons: slabs and
wires, not molecules, whose GMRES cost 20% of water's 0.14 s for no step). Bulk cells keep the Kerker
filter: the uniform model with eps 12 took Si216 11-12 steps against 11, Si64 10 against 11.5, LiF64 12
against 11. eps comes from each step's band gap, eps = 1 + (7.9 eV / gap)^0.92 (at most 20), a fit to PBE
gaps and measured eps_inf of Si, LiF, GaN, MgO, NaCl, SiC, SiO2 and Ar, within a factor two but for diamond
and ZnO; kTF = 0.8 / Bohr (DFTK's default), alpha 0.9. Why eps matters: LiF(001) slabs took 14 and 15 steps
with eps 2 or the plain step, 19 and 21 with eps 12; the Si slabs 15 to 18 with eps 4 or 6 against 13 to 15
with 12. kTF 0.6, 0.8 or 1.1 and L's density scale 1e-4 to 1e-2 moved the 8-bilayer slab by a step or two.

Leto, RTX 4000 Ada, `0d12a26` against the same tree with `mix_diel_eps=0` (the defaults before), H-terminated
Si(111) 1x1 slabs and LiF(001) 1x1 slabs with 20 Bohr of vacuum (6x6x1, 15 and 30 Ha), steps per seed and
median seconds:

| System | before | dielectric model (eps chosen) |
| --- | --- | --- |
| H-Si(111), 4 bilayers (gap 0.95 eV) | 18, 17: 0.91 s | 16, 13: 0.68 s (8.0) |
| H-Si(111), 8 bilayers (0.77 eV) | 43, 33: 6.03 s | 13, 13: 1.58 s (9.5) |
| H-Si(111), 12 bilayers (0.73 eV) | 26, 33: 7.99 s | 14, 14: 3.63 s (10.0) |
| H-Si(111), 16 bilayers (0.71 eV) | not converged in 80 (a wrong state, gap -0.1 eV) | 15, 14: 6.45 s (10.2) |
| LiF(001), 6 / 12 layers (6.4 eV) | 14, 14 / 15, 15 | 14, 14 / 14, 15 (2.2) |

A Kerker filter (q0 0.65) took the Si slabs 18 to 29 steps and the LiF slabs 21 to 35. Water, H2, Si8, Si64,
LiF64, GaN and Ar take the same steps as before, bit for bit (the rule does not choose the model there).

### Several cells at once (29 Nov 2026, night)

The blueprint's multi-structure execution, for training sets of interatomic potentials: `loupdft.concurrent`
runs many cells from host threads (`label(structures, workers=4, **params)` returns energy, forces and
stress per cell; `map_concurrent(fn, items, workers)` for anything else). Every System already owned its
stream, cuBLAS and cuSOLVER handles and arena, the shared caches (radial tables, the GEMM crossover) are
guarded, and ctypes releases the GIL for each library call. Two changes made the systems independent on
the device: the arena's zeroing went from the legacy default stream, which waits for every other blocking
stream of the process, to the system's own stream; and transfers up to 1 MiB pass through a page-locked
buffer of the device instead of the driver's shared staging of pageable memory. The results agree with one
after another to 1e-13 Ha (forces 1e-15), not bit for bit (gated: six Si2 cells with two functionals and
an Ar cell, and an error in one cell reaching the caller).

Leto, RTX 4000 Ada, SCF with forces and stress per cell, cells per second:

| Set | one after another | 2 threads | 3 | 4 | 6 |
| --- | --- | --- | --- | --- | --- |
| 24 small cells (Si2 4x4x4, GaN 2x2x2, water at Gamma) | 8.35 | 11.8 | 13.1 | 14.0 | 13.0 |
| 12 to 24 medium cells (Si8 3x3x3, LiF8 2x2x2) | 1.76 | 2.24 | 2.35 | 2.38 | 2.36 |

(The 2, 3 and 6 thread figures before the page-locked buffer, which added 6% at 4 threads on the small set
and left single systems within 1%.) The device reads 80 to 97% busy with one cell at a time: the gain is
in filling its multiprocessors, not in hiding idle time, and stops at three threads. Per small cell 11 ms
went to building the System (96 ms SCF): since the device pool below 3 to 6 ms, and 16.4 cells per second
from four threads.

### Wavefunction extrapolation along paths (29 Nov 2026, night)

The blueprint's subspace extrapolation for dynamics and relaxations: after a move the converged
wavefunctions of the last three geometries continue with the density's fit of the displacements,
X = X_n + a (X_n - X_n-1 U_1) + b (X_n-1 U_1 - X_n-2 U_2), where U_1 is the unitary closest to X_n-1^H X_n
(the polar factor from the eigenpairs of M^H M, per k-point and spin over all bands: bands that crossed or
mixed line up again) and U_2 that of X_n-2 onto X_n-1 U_1; then orthonormalised (`restart_waves=1`; three
single-precision copies, allocated outside the arena at the first move). Gated: the states reached are the
same as without (5e-9 Ha, forces 2e-6 Ha/Bohr) for complex and real wavefunctions, two spins and PAW, with
fewer H applications in each case.

The first eigensolve after a move does start nearer (one iteration instead of three to the first step's
tolerance), but the steps of a warm start are set by the first density error, about 2.5e-4 on these cells
with or without it, and the mixing takes 8 to 9 steps from there. Leto, RTX 4000 Ada, `tools/bench_path.py`
with eight steps of 0.01 Bohr (rms per coordinate), seconds per geometry (move and SCF, median from the
second move):

| Restart | Si64 | LiF64 | Si2 8x8x8 | Li54 |
| --- | --- | --- | --- | --- |
| single-precision start (the default) | 0.70 | 0.91 | 0.51 | 0.64 |
| ... with extrapolated wavefunctions | 0.94 | 1.02 | 0.60 | 1.17 |
| double precision from the start | 0.83 | 1.31 | 0.69 | 0.90 |
| ... with extrapolated wavefunctions | 0.84 | 1.21 | 0.69 | 0.81 |

With the single-precision start the extrapolated wavefunctions cost steps (Si64 10 to 11 instead of 9; Li54
19 to 30 on four of seven geometries, which the default shows once); in double precision they save 3 to 16%
of the H applications at the same steps, not enough to beat the single-precision start on this card. So the
option stays off. Also tried on the small gated cells and dropped: the first eigensolve's tolerance from
the last restart's first density error (no consistent change, one path 20 steps instead of 10), and the
mixer's history carried into the next geometry (its measured response as the start of the new one: -3 to +3
steps over seven moves). What would cut the steps of dynamics is fewer SCF steps per geometry with a
propagated density (extended Lagrangian Born-Oppenheimer dynamics), not a better start of tight ones.
(Since the XL-BOMD below, on by default for its step budgets, where the steps are fixed.)

### Building and freeing systems (29 Nov 2026, night)

A small cell's label took 9 to 15 ms to build its System and 1.2 ms to free it, against about 100 ms of SCF
(leto; the phases of `commit` timed with a temporary trace). The host's plane-wave spheres took 3.2 ms for
Si2 with its 36 k-points and 7 ms for water, whose density sphere of 78 000 G was enumerated and sorted
twice. The device took 1 to 6 ms: a stream, the cuBLAS and cuSOLVER handles, a cudaMalloc of the arena and
a cudaMallocHost of the bounce buffer, the last two waiting for the whole GPU, other threads' systems
included. Nine to fifteen cuFFT plans took 0.3 ms each, most of them made during the first SCF steps.
Three changes:

- A process-wide pool of devices (`Device::acquire`, `Device::release`): a freed system's device, its arena
  emptied, goes to the next system whose arena fits (at most twice the size, or 64 MiB more). It holds at
  most eight devices and an eighth of the GPU's memory. `LOUPDFT_DEVICE_POOL=0` turns it off and
  `loupdft.release_cached_devices()` frees the kept devices.
- cuFFT plans outlive their transforms. They stay on the device, at most 64 with the oldest dropped first,
  and the next transform of the same shape takes them; only the work area and the stream are bound again.
- The spheres: the box loops produce the packed Miller indices in increasing order, so a stable counting
  sort by |q|^3, with one bucket a plane wave and insertion within, gives the order of the full sort of
  (|q|^2, m) bit for bit. This was checked on fcc, cubic, hexagonal, triclinic and slab cells, and the test
  of the spheres now checks that ties come in Miller order. The default grid takes only the density
  sphere's extent, without building it. Water's density sphere: 8.1 -> 1.9 ms on the PC's host.

Results are those of a new device (gated: a reused device after another grid, plans taken, two systems at
once, the switch). Leto, RTX 4000 Ada, medians per cell in ms:

| Cell | System() before | after | after, pool off | freeing before | after |
| --- | --- | --- | --- | --- | --- |
| Si2 4x4x4, 15 Ha | 11.9 | 3.1 | 11.1 | 1.18 | 0.02 |
| GaN 2x2x2, 26 Ha | 8.5 | 3.1 | 8.2 | 1.21 | 0.01 |
| water at Gamma, 12 Bohr box, 24 Ha | 14.9 | 6.3 | 12.3 | 1.20 | 0.01 |

The SCF is 2 to 3 ms shorter as well (Si2 130 -> 128, GaN 94.7 -> 91.7, water 96.3 -> 93.4 ms), because
its first steps no longer make plans. Label throughput, cells per second, mean of two alternating rounds:

| Set | 1 thread before | after | 4 threads before | after |
| --- | --- | --- | --- | --- |
| 24 small cells (Si2, GaN, water) | 8.2 | 9.2 | 13.9 | 16.4 |
| 16 medium cells (Si8 3x3x3, LiF8 2x2x2) | 1.75 | 1.77 | 2.37 | 2.55 |

What is left of a small system's 3 to 6 ms: the k-point spheres and the density sphere (water 2 to 3 ms),
the uploads, and setting up the grid and ions (about 1 ms).

### Extended-Lagrangian propagation of the density (29 Nov 2026, night)

The blueprint's XL-BOMD (dissipative extended-Lagrangian Born-Oppenheimer dynamics, Niklasson et al.,
J. Chem. Phys. 130, 214109 (2009)). Along a trajectory each SCF starts from an auxiliary density that is
integrated time-reversibly from the earlier ones and the SCF's results:
n_k+1 = 2 n_k - n_k-1 + kappa (d_k - n_k) + alpha sum_m c_m n_k-m. The density is taken beyond the atomic
superposition, kappa, alpha and c_m come from the paper's table for the order K, and the m-sum runs from 0
to K. Controls:
- `restart_xl = K` (3 to 7) propagates the density once K + 1 geometries are known.
- `restart_xl_steps = N` ends each such SCF after N steps and accepts its state (`xl_accepted`;
  `converged` stays false).

The start no longer comes from converged densities, so the SCF's error is damped by the integration
instead of accumulating along the trajectory. Further details:
- d is the mixed density of the last step, not the raw output of the last solve. With the raw output, one
  step a geometry was unstable on Si2: one solve over-responds at long wavelengths, and with kappa near 2
  that is outside the integration's stability region.
- Budgeted geometries repeat no steps.
- `restart_xl_fp32` sets their precision:
  - 1 runs the steps before the last in single precision;
  - 2 runs all of them in single precision, promoting the state afterwards;
  - 0 runs in double;
  - the default (-1) is 1 with fixed occupations and 0 with a smearing.

  The usual exit from single precision (`fp32_until`) does not apply: the propagated start is already
  below it.
- `restart_xl_reset` (1e-2) catches a start that went astray: that geometry converges and the history
  starts again. On the gated cells, the first density errors were 1e-5 to 2.5e-4 for extrapolated starts
  and 2e-5 to 1.2e-3 for propagated ones (the largest while the integration settles).

Gated in `tests/test_xlbomd.py`:
- With K = 3 at the tight tolerances, the propagated starts reach the extrapolated starts' states within
  5e-9 Ha (forces 2e-6 Ha/Bohr). This holds for complex and real wavefunctions and for two spins with a
  smearing.
- Along a prescribed path, two steps a geometry follow the tight states within 2e-9 Ha on Si2 (forces
  2e-5 Ha/Bohr). Two steps from the extrapolated start leave 3e-4 Ha.
- One step a geometry is stable.
- Mode 1 is as accurate as double precision. Mode 2 costs 4e-7 Ha of energy and nothing in the forces.
- The reset rule triggers as specified.

NVE with velocity Verlet on the `System`, leto, RTX 4000 Ada:
- Si64 at Gamma, 12 Ha, PBE: 1000 steps of 2 fs at about 375 K (2 ps).
- Li54 bcc at Gamma, 20 Ha, Marzari-Vanderbilt 0.01 Ha: 200 steps of 1 fs at about 315 K.

Drift of the total energy in meV/atom/ps (the slopes of the two halves in brackets), fluctuation about
the fit in meV/atom, seconds per step (move, SCF and forces; median), with K = 5:

| Si64 | drift | fluctuation | s/step |
| --- | --- | --- | --- |
| default restart, default tolerances (7 steps) | +0.006 (+0.004, +0.004) | 0.029 | 0.574 |
| 3 steps, double | -0.015 (-0.016, -0.001) | 0.027 | 0.393 |
| 2 steps, double | +0.015 (+0.049, -0.074) | 0.072 | 0.318 |
| 3 steps, mode 1 (the default without smearing) | -0.068 (-0.001, -0.072) | 0.034 | 0.235 |
| 2 steps, mode 1 | -0.132 (-0.053, -0.226) | 0.080 | 0.192 |
| 3 steps, mode 2 | -0.028 (-0.141, +0.087) | 0.063 | 0.162 |
| 1 step, mode 2 | +0.007 (+0.108, -0.077) | 0.059 | 0.108 |
| 3 steps a geometry without the propagation (`scf_max_iter=3`, 120 steps) | +5.8 | | 0.143 |

| Li54 | drift | fluctuation | s/step | first density error |
| --- | --- | --- | --- | --- |
| default restart (7 steps) | -0.021 | 0.0045 | 0.682 | 5.8e-5 |
| 4 steps, double | +0.010 | 0.0073 | 0.551 | 2.0e-4 |
| 3 steps, double (the default with a smearing) | -0.016 | 0.0066 | 0.455 | 2.0e-4 |
| 2 steps, double | -0.32 | 0.056 | 0.392 | 2.0e-4 |
| 4 steps, mode 1 | -0.15 | 0.018 | 0.294 | 9.1e-4 |
| 3 steps, mode 1 | -0.18, -0.43 (two runs) | 0.10 | 0.250 | 9.5e-4 |
| 1 step, mode 2 | +4.5 | 0.27 | 0.114 | 4.3e-3 |

Over 2 ps the drifts of every budget stay within the scatter of their halves (0.1 meV/atom/ps). Over
0.6 ps the two-step single-precision runs had read -0.45 and -0.49. The metal is what sets the default
precision: in Li54, single-precision steps raise the propagated starts' errors fivefold.

Tried and dropped:
- Emptying the mixer at the precision switch (`fp32_mix_reset=2`). Si64 was unchanged within the
  scatter, and Li54 came out at +0.69 against -0.43.

With a step budget the extrapolated wavefunctions of `restart_waves` pay: the steps are fixed, so the
nearer start of the first eigensolve is what they save (300 steps):
- Si64: three steps in mode 1 0.235 -> 0.217 s, two in double 0.314 -> 0.244 s. One step in mode 2
  0.109 -> 0.099 s, but its fluctuation went 0.045 -> 0.127, so all-single-precision budgets go without.
- Li54: three steps in double 0.450 -> 0.356 s, two 0.392 -> 0.297 s, four 0.551 -> 0.450 s, at the same
  fluctuation.

So `restart_waves` defaults to -1: on for a budget unless all its steps are in single precision, off
otherwise as before. What a dynamics run sets is `restart_xl=5, restart_xl_steps=3`:
- Si64 0.217 s a step (mode 1 and the wavefunctions, drift -0.005 over 300 steps) against 0.574 s, 2.6
  times;
- Li54 0.356 s (double and the wavefunctions, drift +0.08 over 0.2 ps, fluctuation as the default's)
  against 0.682 s, 1.9 times.

Where a mode-1 frame of three steps goes (leeloo, profile of 30 frames after a warm-up, 203 ms of SCF,
20.5 ms forces, 7.5 ms move): the single-precision Rayleigh-Ritz steps, 37 ms a frame, 29 ms of it
cuSOLVER's dense solves (11 a frame at 2.6 ms). A microbenchmark of one matrix (orders 100 to 460) found
`XsyevBatched` with a batch of one, `Xsyevd` and `Xsyevdx` for the lowest third equally fast (2.05 ms at
320, 2.7 ms at 400). Jacobi (`syevj`) is faster only on nearly diagonal matrices (1.86 against 2.05 ms at
320), and twice as slow on dense ones. The forces' 20.5 ms are 14.4 ms of projector adjoints (two FP64
products over the occupied and empty bands), 5.5 ms of the local term and 0.5 ms of the sums.

### Forces and the extrapolated start of MD frames (29 Nov 2026, night)

With three SCF steps a geometry the fixed costs of a frame weigh more. Profile of 30 Si64 frames after a
warm-up (leeloo, RTX 4000 Ada) and the two changes made:
- Forces 20.5 ms: the projector adjoints 14.4, the local term 5.5, the projector sums 0.5. The adjoints'
  two FP64 products now run over the bands that carry weight only (Si64 128 of 153; the empty bands of
  an insulator have none). The local term took the radial table and the Gaussian of every species form
  factor once per atom and G; they are now made once per G and species. Forces 13.7 ms: adjoints 11.6,
  local term 1.6.
- The wavefunction extrapolation took 17.2 ms a frame, 13.2 of it a double-precision orthonormalisation
  (two Cholesky-QR passes) of a block the next solver orthonormalises anyway. The extrapolation now leaves
  that to the solver (`Eigensolver::vectors_changed`). The single-precision solver does it in its own
  precision, and the double-precision one with one Cholesky-QR pass when the block is within 0.1 of the
  unit (sum of squares of R^-1 - 1 below 1e-2; condition number below 1.3).

The move takes 7.5 ms (projectors 2.8, density history 1.6, ionic fields 1.6, start density 1.5), the
Ewald sum on the host 1.1 ms. Default XL frames (`restart_xl=5, restart_xl_steps=3`), leeloo, before and
after the second change, both with the first:

| | s/step before | after |
| --- | --- | --- |
| Si64, 2 fs (single precision before the last step) | 0.206 | 0.192 |
| Li54, 1 fs (double precision) | 0.350 | 0.342 |

The drift and fluctuation are unchanged (Li54 bit for bit). Against the default restart (0.574 and
0.682 s before the force change) that is 3.0 and 2.0 times.

### The budgeted frame: the move, RMM-DIIS, the energies and the forces (29 Nov 2026, late night)

Profile of 30 Si64 frames (`restart_xl=5, restart_xl_steps=3`, murphy): move 6.3 ms, SCF 167.9 ms, forces
14.1 ms. Changes, each gated in `tests/test_xlbomd.py` and the full suite:

- The move. The projector table is now shape x phase. The shape (radial table, harmonic and (-i)^l of
  each (radial table, lm) pair of a species) is computed once at construction. The phase e^{-i(k+G).r_a}
  takes one sincos per atom and G for all its projectors (2.8 -> 0.32 ms). The density history reads the
  atomic superposition the ionic fields already hold instead of making it again (1.6 -> 0.24 ms).
- RMM-DIIS for the single-precision steps before the last (`restart_xl_rmm = n`, `rmm_diis.cu`;
  Wood-Zunger, Kresse-Furthmueller). It runs a Rayleigh-Ritz step in span X, then works on every band at
  once. Each band minimises |(H - e) x| / |x| over [x0, d1, ..., dn], with d_j+1 = K (H - e) xbar_j, where
  e is the band's Rayleigh quotient (two passes) and K the solver's preconditioner. The per-band
  problems are a few rows and are solved on the host. A generalised Rayleigh-Ritz step (Cholesky inverse of
  X^H X) closes the solve. There is one application of H per direction, with no 3nb subspace and no dense
  eigensolve of order 3nb.
- The single-precision steps before the last evaluate no energy of their output density (2.2 ms each;
  nothing reads it, `energy_history` holds NaN there).
- The forces of an accepted state take the non-local term's two products with the wavefunctions in
  single precision (`restart_xl_forces_fp32`, -1: on with single-precision steps where the device's
  double precision is slow, not on an A100 or H100): 11.9 -> about 1 ms. The term moves by a millionth
  (gated below 1e-6 of the term); the budgeted state is 1e-5 Ha/Bohr off anyway.

RMM-DIIS needs two guards, found along NVE trajectories (Si64 at Gamma, 12 Ha, PBE, 1000 steps of 2 fs at
375 K, leeloo and leto):
- It lets the empty bands drift, and the double-precision step searched only along the bands that carry
  weight (`shrink`). With two LOBPCG iterations there the occupied residual went 2e-5 -> 1e-4 over 450
  frames and the run heated to 415 K (+15 meV/atom/ps). With four iterations it stayed at 4e-6. After
  RMM-DIIS steps the last step now searches along all bands, and with two iterations the residual is flat
  at 1e-5 (3% more applications of H).
- It needs a start near the eigenvectors. With `restart_xl_fp32 = 2` the wavefunctions are not
  extrapolated, and RMM-DIIS in every step heated the cell to 5700 K. It is used only before a
  double-precision last step and from extrapolated wavefunctions; otherwise LOBPCG.

Si64, drift in meV/atom/ps (halves), fluctuation in meV/atom, seconds per frame (median), mode 1:

| | drift | fluctuation | s/frame | H applications |
| --- | --- | --- | --- | --- |
| LOBPCG, `eig_iter` 4 (the default until now; `79933cd`) | +0.071 (+0.017, +0.075) | 0.038 | 0.190 | 1759 |
| LOBPCG, `eig_iter` 2 | -0.001 (-0.074, +0.051) | 0.036 | 0.172 | 1509 |
| RMM-DIIS 2 directions, `eig_iter` 4, shrink in the last step | +0.006 (+0.043, +0.001) | 0.028 | 0.160 | 1470 |
| RMM-DIIS 3 directions, `eig_iter` 4, shrink | +0.015 (+0.043, +0.010) | 0.028 | 0.167 | 1767 |
| RMM-DIIS 2, `eig_iter` 2, shrink | +15.0 (415 K) | 1.34 | 0.145 | 1335 |
| RMM-DIIS 3, `eig_iter` 2, shrink | +0.45 | 0.031 | 0.144 | 1488 |
| RMM-DIIS 2, four steps, `eig_iter` 2, shrink | +0.010 | 0.029 | 0.161 | 1793 |
| RMM-DIIS 3, two steps, `eig_iter` 2, shrink | +1.18 | 0.088 | 0.125 | 1029 |
| RMM-DIIS 2, `eig_iter` 2, no shrink, single-precision force products (`bbbef99`) | +0.068 (+0.148, +0.046) | 0.034 | 0.134 | 1377 |
| the same, double-precision force products | +0.074 (+0.158, +0.046) | 0.034 | 0.145 | 1377 |
| RMM-DIIS 2, `eig_iter` 4, no shrink | -0.065 (+0.010, -0.093) | 0.033 | 0.161 | 1528 |
| RMM-DIIS 2, `eig_iter` 2, no shrink, one iteration in the last step | +13.2 (419 K) | 0.39 | 0.112 | 1224 |

Profile of the RMM-DIIS row at 0.134 s (30 frames, leto): move 6.3 ms, SCF 125.7 ms, forces 3.0 ms (14.1
before; projector adjoints 0.8 ms). Per frame in the SCF:
- dense eigensolves 29.9 ms: the last step's two Rayleigh-Ritz problems of order 3nb on the GPU in
  double precision, 20 ms, and the host's problems of order nb, 10 ms;
- the two RMM-DIIS solves 26.2 ms, 10.9 of it their four Rayleigh-Ritz steps;
- the last step's double-precision H X, 25 ms (non-local 14.4, local 10.6);
- its Gram matrix and update, 10.7 ms;
- potential 8.5 ms, density 7.8 ms;
- the search block's orthonormalisation now that the last step searches along all bands, 3.9 ms (searching
  along all bands costs 6.5 ms a frame).

The energies of the output density are now 2.2 ms a frame instead of 6.6.

The `eig_iter` study before it (LOBPCG, `2912d19`, same cell): 3 iterations +0.048 / 0.034 / 0.190 s,
2 +0.004 / 0.031 / 0.177 s, 1 +0.156 / 0.030 / 0.134 s. Li54 (Marzari-Vanderbilt, all three steps in
double precision, 400 steps of 1 fs): 4, 3 and 2 iterations give the same run (drift +0.025, fluctuation
0.0095, 0.337 s), one iteration +1.15 meV/atom/ps. So a budget's steps take their own count,
`restart_xl_eig` (2; the first step twice as many as usual), and `eig_iter` (4) stays what the
converging SCF uses. A last step of one iteration alone (tried as `restart_xl_eig_last=1`, then removed)
left Li54 as it was (+0.039, 0.0096, 0.340 s) and heated Si64 after RMM-DIIS steps to 419 K
(+13 meV/atom/ps, 0.112 s).

The defaults on `52ed62d` (leto, Si64 as above): RMM-DIIS 2 with `restart_xl_eig` 2 +0.067 / 0.034 /
0.134 s / 1377 applications, LOBPCG with `restart_xl_eig` 2 -0.045 / 0.034 / 0.159 s / 1512.

A second cell decided against RMM-DIIS as the default. Beta-cristobalite SiO2 (24 atoms, 25 Ha, PBE,
1000 steps of 1 fs at about 1160 K, `8f11d43`, murphy):

| | drift | fluctuation | s/frame |
| --- | --- | --- | --- |
| LOBPCG, `restart_xl_eig` 2 | +0.92 | 0.24 | 0.070 |
| LOBPCG, `restart_xl_eig` 4 | +0.92 | 0.26 | 0.083 |
| RMM-DIIS 2 (guards as above) | +22.8 | 0.56 | 0.057 |
| converged SCF every step (about 8 steps) | -0.080 | 0.089 | 0.265 |

The diagnostic (`.scratch/md_sio2_diag.py`, local, 250 fs, every 25 frames against a tight SCF of the
same geometry) found no failing solve: the gap stays 4-5.5 eV, the residuals and density errors are as
LOBPCG's (2-3e-5, 1e-4), the energy error is below 0.001 meV/atom. But the force error works along the
velocities: its power F_err.v was positive in 8 of 9 samples, a mean of about +22 meV/atom/ps (LOBPCG's
changes sign, a mean of about +4). That is the heating. Taking each RMM-DIIS direction's part in span X
out (two products with the block a direction) left it as it was (+29 on average, 8 of 9 positive), and
was removed again. So `restart_xl_rmm` is 0 by default; RMM-DIIS stays an option for cells like Si64.

### The budget's double-precision step: one iteration, H X in single precision (29 Nov 2026, night)

Profile of the default above (`f56ecd2`, Si64, 30 frames, murphy): SCF 151 ms a frame, of it the dense
eigensolvers 41 ms (the double-precision last step's 23.6, the single steps' 17.5) and the one
double-precision H X after the move 24.6 ms (non-local GEMMs 14.2, local FFTs 10.4). The RTX 4000 Ada runs
double precision at 1/64 of single. cuSOLVER on it (`.scratch/bench_eig.sh`, leeloo), orders of the
projected problems for nb = 153:

| order | syevd double | syevdx double (lowest nb) | syevd single | syevj double | host dsyevd (1 thread) |
| --- | --- | --- | --- | --- | --- |
| 153 | 2.98 ms | 2.97 | 0.70 | (diagonal: 0.12) | 0.47 |
| 283 | 7.40 | 7.30 | 1.79 | 33.1 | 4.13 |
| 413 | 10.9 | 10.5 | 2.71 | 70.1 | 9.91 |
| 459 | 12.2 | 11.5 | 3.10 | 86.4 | 13.0 |

The batched routine matches syevd; a double GEMM of 413 x 153 x 413 takes 0.21 ms. Moving problems up to
order 320 to the host (`host_eig=320`) cost more than it saved: the single steps' problems went there too
(SCF 127.5 -> 132.2 ms). A single-precision solve refined in double was not built: the refinement and a
Rayleigh-Ritz step in double take back most of the 8 ms.

Two cheaper changes instead, NVE as above (drift meV/atom/ps / fluctuation meV/atom / s a frame):

- One eigensolver iteration in the budget's last step (`restart_xl_eig_last`, default 1; the other steps
  keep `restart_xl_eig` 2, the first twice as many). Si64 (leto): -0.011 / 0.036 / 0.159 -> +0.026 /
  0.038 / 0.139. SiO2 at 1160 K (murphy): +0.91 / 0.24 / 0.070 -> +0.70 / 0.25 / 0.061 and, a second
  run, +0.60. Li54 as before. The first step is what matters: two iterations there instead of four heated
  SiO2 by +16.6 (Si64 was fine), and six with one in the last step gave +0.36 / 0.064 s (not taken).
  Two-step budgets left SiO2 at -2.2 to -2.9 with twice the fluctuation (0.58).
- The full H X of a budget's double-precision step after the move in single precision
  (`restart_xl_h_fp32`, -1: where the device's double precision is slow; `EigenOptions::single_refresh`).
  The step's state is accepted at residuals near 5e-5, far above single-precision rounding. But its
  eigenvalues carry that rounding, 1e-7 |H x| (Si2: their sum 5e-7 Ha off, the local part 4e-7 and the
  non-local part 2e-7 of it), and the band energy took them. Such a step now takes its band energy from
  the wavefunctions: sum w <x|T + V_nl|x> in double precision (one projection) plus int veff rho_out, the
  same quantity (1e-12 Ha apart on Si2 and SiO in double precision; `Hamiltonian::kinetic_nonlocal_energy`).
  Si64 +0.021 / 0.037 / 0.138 -> +0.039 / 0.038 / 0.115; SiO2 +0.58 / 0.24 / 0.060 -> +0.49 / 0.25 /
  0.053; Li54 (all steps in double precision) +0.040 / 0.0096 / 0.333 -> +0.038 / 0.0104 / 0.269.

Taking the band energy from the wavefunctions at every step of an all-double budget cost Li54 a projection
a step (0.269 -> 0.299 s); it is now taken for the state a budget accepts only (its last step, or a step
before it that passes the convergence test), the steps before keeping the eigenvalues' sum. The defaults
against those of `f56ecd2` (`restart_xl_eig_last=0, restart_xl_h_fp32=0`), tree `d7b78e7` (SiO2 `3670587`,
the same code but for that restriction):

| | before | now |
| --- | --- | --- |
| Si64, 1000 x 2 fs (murphy) | +0.008 / 0.034 / 0.160 s | -0.002 / 0.035 / 0.124 s |
| SiO2 at 1160 K, 1000 x 1 fs (leeloo) | +0.93 / 0.24 / 0.069 s | +0.56 / 0.24 / 0.053 s |
| Li54, 400 x 1 fs (leeloo) | +0.024 / 0.0095 / 0.334 s | +0.041 / 0.0095 / 0.279 s |

Full suite on `d7b78e7`: 544 passed (leto). Still the largest items of a Si64 frame: the single steps'
Rayleigh-Ritz problems in single precision (17 ms), the last step's one of order nb + na in double
(7 ms), the search blocks' Gram matrices and Cholesky factors on the host (about 15 ms in all).

### The orthogonalisation ladder and the silent-failure checks (30 Nov 2026)

The blueprint's MRCQR tier and the checks for its silent failures 5, 6, 8 and 10 (section 11):

- **Cholesky QR twice fails loudly on these sets.** The gate's sets have log-spaced singular values.
  LAPACK's CholQR2 (NumPy) keeps their orthogonality at 3e-15 up to kappa 1e8. Its first factorisation
  breaks down at about 3e8. The blueprint's silent mode, where the factorisation succeeds but
  orthogonality is lost, did not appear on these sets. Tier 0 hands over at an estimated kappa of 1e6,
  well inside that window. The estimate is the first factor's diagonal ratio, which bounds kappa from
  below.
- **cuSOLVER's geqrf in CUDA 13 asks for 50M elements of workspace whatever the size.** That is
  805306368 bytes complex and 402653312 real, on both the legacy and the 64-bit interfaces; the 3 nb x nb
  sketches would have needed kilobytes. The sketch's QR therefore runs on the host (LAPACK, or a portable
  Householder fallback): one download of nks 3nb x nb matrices and one upload of the R factors. It runs
  only for sets that tier 0 hands over.
- **Zero rows stay zero.** The triangular solve and the Cholesky pass combine columns row by row, so
  padded plane-wave slots stay zero at any kappa. A set with an exactly duplicated column therefore comes
  out orthonormal on the sphere, its extra direction drawn from the set's rounding. MRCQR rejects a set
  only when the R factor's diagonal ratio is not finite; the orthonormality check after the pass decides
  the rest.
- **Ewald's sums were not deterministic.** With OpenMP's dynamic schedule and a critical section, the
  order in which threads added their partial sums changed from run to run, and the forces differed by
  1e-17 between identical runs (`tools/sanitize.sh --repeat`). Static round-robin and partials added in
  thread order now make five runs bitwise identical in energy, forces and stress.
- **compute-sanitizer** (leeloo and murphy, toolchain 13, the arena in checked mode with one cudaMalloc
  per buffer). The 8 cases cover:
  - k-points, the XL path and its restarts;
  - symmetry;
  - SiO at the Gamma point (real wavefunctions);
  - spin-polarised Fe with smearing;
  - r2SCAN;
  - DFT+U;
  - PAW;
  - ultrasoft Au.

  Results by tool:
  - initcheck: no errors;
  - synccheck: no errors;
  - memcheck: 168 reports, every one a CUDA API error from cuBLASLt's own kernel lookups inside
    `cublasLtDDDMatmulAlgoGetHeuristic` (`$__internal_*_$__cuda_sm20_div_u64 cannot be found in library`),
    none in the engine's kernels;
  - racecheck (murphy, `--racecheck-report hazard`): 0 hazards, neither errors nor warnings.

  The energies under the sanitizers equal those of plain runs to all 12 printed digits.
- **Egg-box and translations** (`tests/test_silent_failures.py`, Si with k-points, triclinic SiO at Gamma,
  LiF with core correction, tight tolerances):
  - a shift by whole grid steps changes E by 1e-14 Ha;
  - a shift of (0.13, 0.27, 0.41) grid steps changes it by up to 4.3e-6 Ha/atom.
- **Smearing at 0.05 Ha.** Displaced fcc Al (4 atoms), Marzari-Vanderbilt, Methfessel-Paxton, Gaussian
  and Fermi-Dirac smearing:
  - the electron count holds to 1e-9;
  - the free energy's central difference (h = 2e-3 Bohr) matches the forces to 4e-9 to 9e-9 Ha/Bohr.
- **The ladder costs nothing measurable on ordinary sets.** The A/B ran on leeloo against `d7b78e7` (the
  same code without the ladder's condition estimate): two rounds, four starts each, the first start
  dropped. Energies are identical in every digit; the medians (s) are:

  | system | before | now |
  | --- | --- | --- |
  | si8 | 0.0725 / 0.0722 | 0.0724 / 0.0724 |
  | water | 0.1385 / 0.1382 | 0.1386 / 0.1385 |
  | gan | 0.0987 / 0.0987 | 0.0988 / 0.0988 |
  | si64 | 0.8495 / 0.8502 | 0.8500 / 0.8509 |

  The estimate (one small kernel and a download) costs 50 µs a call: Si64's 6 single-precision calls take
  9.09 ms against 8.79 ms. Si64's SCF never reached tier 1: its profile has no MRCQR timer.
- **tau mixed with the density.** Blueprint, Track 4; the cell is AFM-II FeO (Fe of alternate (111)
  planes as two species), NC Fe and O, r2SCAN, 20 Ha, 2x2x2 k-points, cold smearing 0.01 Ha.
  - The failure: the SCF oscillated with period two (energies alternating by 0.05 Ha, the density error
    3e-2 / 1.5e-2) and did not converge in 300 steps. PBE on the same cell converged in 28.
  - The cause: each step paired the mixed density with the last output's tau, taken whole.
  - The fix: tau now rides along on the device with the density's Anderson coefficients and the plain
    step (`mix_tau`, `Mixer::set_passenger`). Its residual int |tau_out - tau_in| / int tau must also
    fall below 10 rtol. FeO then converges in 27 steps (31 in mixed precision).
  - The other r2SCAN cells of the tests are within a step either way (Si, LiF, triclinic SiO,
    spin-polarised Li, the Li slab, triplet O2, H2 in a 16 Bohr box). The exception is H2 in a 10 Bohr
    box at tight tolerances in mixed precision: 23 steps become 36; in double precision 44 become 42.
  - Measuring tau's residual in the inner products as well, with weights 0.1 to 10, gained nothing, so
    it was not kept.
  - The instability is linear: tau must be mixed at every density error. Mixing it only while the
    density error was above a threshold and taking it whole below (leeloo, sm_89, steps double / mixed;
    200 is the limit):

    | cell | tau whole | tau mixed | whole below 1e-3 | 1e-4 | 1e-5 | 1e-6 |
    |---|---|---|---|---|---|---|
    | AFM-II FeO | 200 / 200 | 27 / 31 | 200 / 200 | 200 / 200 | 184 / 200 | 126 / 180 |
    | FeO, distorted | 200 / 200 | 34 / 34 | 200 / 200 | 200 / 200 | 200 / 200 | 200 / 200 |
    | spin-polarised Li | 15 / 15 | 15 / 16 | 15 / 16 | 16 / 16 | 15 / 16 | 15 / 16 |
    | H2, 16 Bohr box | 15 / 19 | 15 / 29 | 14 / 17 | 16 / 19 | 15 / 17 | 15 / 23 |
    | H2, 10 Bohr box | 44 / 23 | 43 / 39 | 44 / 43 | 43 / 44 | 44 / 37 | 44 / 39 |

    So there is no option for it. The cost is H2 in the 16 Bohr box in mixed precision (19 steps become
    20 on sm_120, 29 on sm_89, the energy within 2e-8 Ha of double precision): where the v_tau floor
    acts, the functional is not stationary, its energy moves by 5e-8 Ha at a density error of 1e-7, and
    the single-precision noise walks the last steps around etol. Its test allows 40 steps.
  - Wall times with r2SCAN (murphy, two rounds of two warm runs, the same build with `mix_tau` 0 and 1):
    Si64 0.926 -> 0.920 s (10 steps each); LiF64 1.502 -> 1.449 s (11 steps, H applications per band
    35.1 -> 34.5).
- **Automatic damping, measured and dropped.** The detector: when the energy change of three
  double-precision steps in a row alternated in sign and the density error had not halved over two steps
  (and was above 1000 rtol), it halved the charge and magnetisation steps (down to 0.05) and restarted the
  history.
  - On ordinary cells it never acted (Si, triclinic SiO, bulk Al, spin-polarised bcc Fe).
  - Where it acted, it cost steps: a Li slab of 8 layers mixed at alpha 0.9 without the LDOS term went
    from 36 to 51 steps, one of 14 layers at 0.6 from 52 to 53. The Anderson history had been damping the
    oscillation already, and the restart threw that history away.
  - On FeO with tau taken whole it halved the steps three times and the SCF still oscillated: the
    overshoot was in tau, which a density step does not damp.
- **The FeO checks (silent failures 1 and 4, `tests/test_mgga.py`):**
  - with symmetry, the AFM-II group of 12 operations: 4 k-points against 8; energy 1.3e-13 Ha, forces
    1.1e-10 Ha/Bohr, stress 9e-13 Ha/Bohr^3 from the run without symmetry;
  - the distorted cell (net moment 0.006, |m| 7.17): the Richardson-extrapolated force quotient within
    1.2e-10 Ha/Bohr, the stress quotient at constant basis within 1.9e-8 Ha/Bohr^3.
- **PAW stress at high pressure (silent failure 3, `tests/test_paw.py`):** Si2 compressed to a = 9.0 Bohr
  (V/V0 = 0.68, 108 GPa), its augmentation spheres 0.08 Bohr apart. Against QE 7.6 the energy is 2.4e-8 Ha
  and the stress 3e-9 Ha/Bohr^3 apart; the stress quotient at constant basis is within 3.6e-9.
- **Mixed precision at 100k plane waves (silent failure 7, `tools/check_precision_large.py`, murphy).**
  Si216 with displacements at 18 Ha (104415 plane waves, 518 bands, Gamma), 15 steps each. Mixed and
  double precision agree to 2.2e-12 eV/atom in the energy, 1.9e-8 eV/A in the forces, 8.6e-14 Ha/Bohr^3
  in the stress and 1.3e-11 Ha in the occupied eigenvalues. The SCF takes 25.6 s mixed against 183 s in
  double precision.
- **Heavy damping (silent failure 9, `tests/test_silent_failures.py`).** Displaced Al, cold smearing
  0.02 Ha. Under heavy damping, an energy-only stop (scf_rtol out of the way) left the density error at
  6e-5 to 2e-4 and the forces 1e-5 to 4e-5 Ha/Bohr off; the energies were within 1e-9 to 9e-9 Ha of the
  converged one, inside the energy tolerance, so only the forces showed it. With the residual criterion
  the forces are within 2.4e-7.

  | mixing | energy-only stop | with the residual |
  | --- | --- | --- |
  | plain, alpha 0.1 | 19 steps | 29 steps |
  | plain, alpha 0.05 | 19 steps | 43 steps |
  | plain, alpha 0.02 | 69 steps | 315 steps |
  | Anderson (history 8), alpha 0.02 | 17 steps | 30 steps |

### The stress-test suite (30 Nov 2026)

`tools/stress_suite.py` runs the blueprint's tiers 1 to 4 (tier 5, the ACWF set, needs its reference data,
a download not yet asked for). PseudoDojo 0.4 PBE standard data sets (`tools/collect_pseudos.sh`), cold
smearing for the metals. Each case runs its checks and prints one line per check against the bound; the
exit status is 1 if any fails. `--tier`, `--case`, `--list`.

- **Checks.** Forces against a 5-point difference (Richardson of the central quotients at h and 2h, h =
  1e-3 Bohr), bound 1e-6 Ha/Bohr per component; stress against the 5-point difference of E along a random
  symmetric strain at constant basis, 1e-6 Ha/Bohr^3; symmetry on against off (energy per atom, forces,
  stress, |m|), 1e-8, and the number of operations found; SCF steps at the default tolerances (slabs), < 20.
- **Tier 1** (Si, diamond and MgO with PBE and r2SCAN, GaAs, cubic BaTiO3; murphy, 27 s): 42 of 42. The
  largest deviations are 2.98e-10 Ha/Bohr in the symmetry check (MgO) and 5.2e-10 Ha/Bohr^3 in the stress
  (GaAs).
- **Tier 2** (bcc Fe and fcc Ni with PBE and r2SCAN, AFM NiO with r2SCAN and with PBE+U 0.22 Ha on Ni 3d,
  olivine LiFePO4 spin-polarised; murphy, 1000 s): 42 of 44. NiO keeps its 12 operations (4 k-points
  against 8); its forces are within 3.1e-11 (r2SCAN) and 5.9e-11 (U) Ha/Bohr of the difference. LiFePO4
  did not converge in 300 steps (below).
- **Tier 4** (diamond, bcc Fe and ReO3 at V/V0 = 0.85 and 1.15 and sheared by 15%, PBE and r2SCAN,
  isotropic dE/dV against -tr(sigma)/3 and the 5-point difference): 36 of 36. All but one family are
  within 2.3e-10. ReO3 with r2SCAN is the exception: 1.3e-7 to 3.7e-7 in dE/dV.
- **ReO3 with r2SCAN: the difference quotient, not the stress.** Richardson at h = 1e-3 gives 2.4e-7, at
  h = 2.5e-4 it gives 2.3e-9, and PBE gives 9e-12 at both. The analytic stress is right; the r2SCAN
  energy of this cell has large higher-order terms in the strain. They go with O's non-linear core
  correction at 30 Ha: without it the quotient is within 1.4e-12, without Re's it is still 1.1e-7, at
  45 Ha it is 4.7e-12. Moving the v_tau floor (-0.9 to -1e11) changes nothing (no grid point reaches
  it). Plausibly the core charge's truncation ripple, where r2SCAN's iso-orbital indicator is sensitive.
  It is within the bound and is left as it is.
- **Olivine LiFePO4 needs U.** Ferromagnetic PBE (Pnma, 28 atoms, 1x2x2 k-points, cold smearing): the
  moment is 16.000 from the first steps (high-spin Fe2+), but the density error wanders between 1e-4 and
  3e-3 for 300 steps. Each Fe2+ leaves one minority electron among nearly degenerate d levels. Variants
  that did not help (leeloo, 300 steps each): default tolerances, smearing 0.01, alpha 0.2, history 12,
  and double precision throughout (1.2e-4 after 300 steps, 1587 s: not a single-precision effect).
  Damping the magnetisation (alpha_mag 0.5 against the default 1) let it creep down to 3.3e-7 in 300
  steps, short of the suite's 1e-10. With U = 0.16 Ha (4.35 eV) on Fe 3d it converges in 79 steps at
  the suite's tolerances, and the suite now runs it that way (`lifepo4_u`).
- **alpha_mag over the magnetic cases** (leto, default tolerances, steps for alpha_mag 1.0 / 0.5 / 0.3):
  bcc Fe 14 / 14 / 19, fcc Ni 16 / 13 / 19, AFM NiO with r2SCAN 17 / 19 / 25, with U 24 / 23 / 25,
  LiFePO4 with U 42 / 59 / 53, the small Fe and O2 tests 12 / 14 / 17 and 12 / 13 / 17. Plain-PBE
  LiFePO4 (150 steps at most): not converged at 1.0 and 0.5, 97 steps at 0.3. The default of 1 stays;
  0.3 is the setting to try first for a magnetic case that wanders.
- **Slabs (tier 3), against the blueprint's gate of fewer than 20 SCF steps** (default tolerances; leto,
  RTX 4000 Ada):
  - Al(100), 12 layers and 15 Å of vacuum, 8x8x1: 21 to 22 steps under every variant tried. The suite
    first failed it for too few bands: 26 default bands for 36 electrons left the highest filled to
    1.3e-3, so it runs with 32.
  - Pt(111)+CO, 2x2, 4 layers, CO on top, 4x4x1, cold smearing 0.01: 44 steps (68 s).

    | variant | steps |
    | --- | --- |
    | GMRES budget 90 (restarted every 30) | 39 |
    | ... and no cap, tolerance 1e-2 / 1e-3 / 1e-4 / 1e-5 | 37 / 39 / 42 / 40 |
    | ... and the switch to double precision at 1e-3 | 34 |
    | ... and history 12 | 37 |
    | ... and history 12, mixer emptied at the switch | 33 |
    | ... all four | 37 |
    | history 12 | 37 |
    | without the LDOS term | 40 |
    | the LDOS model's cell average (`ldos_model 2`) | 62 |
    | alpha 0.3 / 0.7 | 58 / 47 |
    | smearing 0.02 | 35 |
    | double precision throughout | 31 (247 s) |

    Bulk bcc Fe and fcc Ni (13 to 16 steps) do not move under any of them. The screening solve's accuracy
    is not what limits Pt+CO: it needs 60 to 100 GMRES iterations for 1e-4, and solving to 1e-2 or to 1e-5
    gives the same step count. A solve cut off before its tolerance does cost steps: each step then
    applies a different operator. The budget is now 90 (`MixerOptions::screen_iter`, `mix_screen_iter`,
    `mix_screen_tol`; restarted from the true residual every 30). Every case measured before stops within
    30, so nothing else changes. Pt+CO stays above the gate. Its density error sits at 1e-4 for eight
    steps after the switch to double precision and then falls by a factor 0.75 a step. Not solved.
  - **More eigensolver iterations per step (`eig_iter` 6 against the default 4).** These take Al(100)
    under the gate: 14 steps against 22 and 1.14 s against 2.24 s, with fewer H applications (50 a band
    against 86). In its tail the solves had stopped at 4 iterations with residuals of 0.4 to 1 times the
    density error, against the 0.1 asked. Pt+CO does not move (38 steps, 66 s against 60 s). Not the
    default: over five seeds each (leto, `tools/bench_seeds.py`, median SCF time):

    | system | eig_iter 4 | eig_iter 6 |
    | --- | --- | --- |
    | Si2, 8x8x8 | 0.074 s, 11 steps (11-11) | 0.096 s, 19.2 steps (11-27) |
    | Si8 | 0.072 s, 16.2 | 0.070 s, 15.4 |
    | Si64 | 0.867 s, 11.6 | 0.770 s, 11.0 |
    | LiF64 | 1.102 s, 11.0 | 1.233 s, 11.8 |
    | H2 in 16 Bohr | 0.422 s, 24.6 (15-39) | 0.494 s, 23.2 (15-28) |
    | O2 | 0.564 s, 11.4 | 0.587 s, 11.6 |
    | Fe, water, GaN, Li54 | the same | the same |

    One seed each, from the stress suite: bcc Fe 0.334 -> 0.318 s, fcc Ni 0.646 -> 0.583 s, AFM NiO with
    r2SCAN 2.43 -> 2.63 s. A rule for when the extra iterations pay (the slab's solves lag, Si2's do not
    need them) is not found yet.

### Direct minimisation, a fixed moment, adaptive CheFSI (30 Nov 2026)

- **Direct minimisation** (`src/solvers/scf_direct.cu`, `direct_min`; blueprint Track 4's Grassmann
  fallback). Preconditioned conjugate gradients (Teter preconditioner, Polak-Ribiere with restarts) on
  the occupied bands of every channel, projected onto the tangent space, Cholesky QR retraction. There is
  no density mixing: the potential is that of the vectors themselves. One eigensolve at the end gives
  eigenvalues and empty bands. Norm-conserving data sets, fixed occupations, no U; real vectors at Gamma
  and meta-GGAs (tau from the vectors) work.
  - `direct_min = 1` takes over an SCF that ran out of steps; `direct_min = 2` runs after
    `direct_min_start` (4) SCF steps.
  - Converged by the SCF's own tests after the final eigensolve: the density of the eigenvectors against
    that of the minimised vectors, below rtol.
  - The line search: first a parabola through E(0), E'(0) and one trial energy. It reached the SCF energy
    to 1e-12 Ha in 20 iterations on Si, then stalled at |G| = 4e-8, where steps change E by 1e-16 of
    itself. Now the secant of the directional derivative 2 Re sum w <D|G(l)> at the trial point (gradients
    keep their digits), with a backtracking guard. Si (2x2x2): 52 iterations after 4 SCF steps against 15
    SCF steps, the same energy to 1e-15 Ha, residual 4e-12; LiF at Gamma: 31 against 14.
  - Tests: `tests/test_direct_min.py` (Si with k-points, LiF at Gamma with real vectors, triclinic SiO
    with r2SCAN: energy, forces, stress against the SCF; a second SCF on the same system) and the spin
    case in `tests/test_fixed_moment.py`. A second SCF had ended with an eigensolver residual of 5e-3:
    the solver's own state outlived the vectors the minimisation wrote; it now orthonormalises them
    when the solver does not take the new vectors (`Eigensolver::vectors_changed`).
  - Speed (murphy, RTX 4000 Ada, default tolerances, one run each; the same energy to 1e-10 Ha):

    | system | SCF | direct_min = 2 |
    | --- | --- | --- |
    | Si8 | 16 steps, 0.071 s | 57 (53 direct), 0.255 s |
    | Si64 | 11, 0.95 s | 46 (42), 6.73 s |
    | LiF64 | 11, 1.57 s | 26 (22), 6.16 s |
    | water | 13, 0.148 s | 27 (23), 0.289 s |
    | O2, fixed moment 2 | 11, 0.72 s | 44 (40), 5.25 s |

    The SCF is 2 to 7 times faster wherever it converges. The minimiser is the fallback it was planned
    as, not a default: each iteration costs two energy evaluations (trial and secant step), and its
    preconditioned CG needs more iterations than the mixed SCF needs steps on these gapped systems.
- **A fixed total moment** (`fixed_moment`, QE's tot_magnetization): each spin is filled with
  (N +- M) / 2 electrons to its own Fermi level (`fermi_up`, `fermi_down`), with fixed occupations or a
  smearing. Fixed occupations with two spins had been refused before; a spin-polarised insulator needed a
  smearing. The gap is taken per spin (the dielectric model's and the Python warning's), and the default
  band count follows the majority spin. Test: triplet O2, fixed occupations at M = 2 against the free run
  with a narrow smearing (energy within 1e-9 Ha, forces 1e-7). With it, the direct minimisation runs
  with unequal occupied sets in the two spins (7 and 5 bands, the extra columns masked).
- **CheFSI with an adaptive degree** (`chefsi_degree = 0`). Each iteration picks the degree that would
  bring the slowest wanted band still above the tolerance down to it: log(r / tol) / log(|t| +
  sqrt(t^2 - 1)), with t the band's position against the damped interval, between 4 and 40. Murphy, one
  run each:

  | system | degree 8 | degree 12 | adaptive | LOBPCG |
  | --- | --- | --- | --- | --- |
  | Si64 | 24 steps, 21.4 s | 12, 13.9 s | 11, 14.0 s | 11, 0.96 s |
  | LiF64 | 13, 18.8 s | 11, 20.3 s | 13, 19.7 s | 11, 1.58 s |

  The adaptive degree does as well as the best fixed one on Si64 and no better on LiF64. CheFSI itself
  is 13 to 15 times slower than LOBPCG at 64 atoms (24000 against 3200 to 4500 H applications): its
  case is N_b > 1000, where LOBPCG's Rayleigh-Ritz of 3 N_b dominates, not yet measured here.

### CheFSI with an overlap, real vectors and a single-precision filter (30 Nov 2026, day)

Commits `1cac1d1`, `1e9221c`, `f407991`; the full suite on each (594, 596 and 600 passed; murphy, leeloo).

- **S^-1 by Woodbury** (`Hamiltonian::apply_s_inv`). S = 1 + B q B^H; per atom q = U L U^T on the host
  (Jacobi), dropping eigenvalues below 1e-12 of the atom's largest, so S^-1 = 1 - B K B^H with
  K = U (L^-1 + U^T B^H B U)^-1 U^T per k-point. The small matrix is Hermitian and may be indefinite: it
  is inverted through `heev_batched`. K is kept and rebuilt when the projectors change
  (`NonlocalProjectors::version`). |S^-1 S x - x| / |x|: 6e-13 (ultrasoft Au2), 5e-11 (PAW Si2).
- **CheFSI of S^-1 H** (`Chefsi`): plain orthonormalisation, then in the S metric; residual
  |H x - eps S x|; Lanczos bounds in the S inner product; one more block (S x). Against LOBPCG in double
  precision: ultrasoft Au2 (one and two spins) within 1e-9 Ha, spin-polarised PAW Fe2 within 5e-13 Ha in
  the same 25 steps; eigenvalues 1e-8, forces 1e-7 (tests/test_chefsi_overlap.py).
- **An indefinite S.** JTH 1.1 silicon has q eigenvalues from -9.24 to +0.008, and S on the plane-wave
  basis has one negative eigenvalue per atom: -0.0034 at 15 Ha, -0.0043 at 20 Ha, -0.0044 at 25 Ha (Si2,
  Gamma, displaced or not): it is the data set, not the cutoff (at 10 Ha S is still positive, 0.010).
  H x = eps S x then has complex eigenvalue pairs (with the local part of H alone: 31.7 +- 15.6i Ha, of
  zero S norm), which a Chebyshev polynomial of S^-1 H amplifies: the first try ended in a failed
  eigensolve. LOBPCG never leaves the span of the bands and does not meet them (the QE gates pass). The
  number of negative eigenvalues of S is pos(M) - pos(L) for M = L^-1 + U^T B^H B U (inertia of the
  bordered matrix), free from the Woodbury setup: `Hamiltonian::s_negative_directions`. CheFSI refuses
  such a system with a message naming lobpcg. JTH Fe (18 projectors, q indefinite as well) has a
  positive S. Not built: deflating the 2 n_neg-dimensional invariant subspace of the complex pairs (a
  non-Hermitian eigenproblem per k-point and SCF step).
- **Real wavefunctions at Gamma**: the block products through `wave_gemm`, a real symmetric
  Rayleigh-Ritz problem, the Lanczos start from `random_start`. Equal to complex vectors and to LOBPCG
  within 1e-9 Ha (triclinic SiO, ultrasoft Au2).
- **The filter in single precision** (`Chefsi::filter_single`; `precision = "mixed"`, the default, with
  `eigensolver = "chefsi"`). For a Ritz pair (x, eps) with residual r = A x - eps x, p(A) x = p(eps) x + d.
  The scalars p_k(eps) follow the recurrence on the host; d_k follows it with the source
  a_k p_{k-1}(eps) r and is of the size of r. Computing d in single precision leaves an error relative to
  the residual, so the filter stays single down to convergence (the same idea as the mixed LOBPCG tail);
  the Rayleigh-Ritz step is double. Against the double-precision filter: energy within 1e-9 Ha,
  eigenvalues 1e-8, forces 1e-7, step counts within 2 (Si with k-points, ultrasoft Au2 complex and real,
  PAW Fe2).
- **Timings** (`tools/time_chefsi.py`, RTX 4000 Ada, default tolerances, medians over 2 or 3 seeds after
  a warm-up, variants alternating; every energy within 2e-10 Ha of the others):

  | system (leto / leeloo) | LOBPCG mixed | LOBPCG double | CheFSI double | CheFSI mixed |
  | --- | --- | --- | --- | --- |
  | PAW Fe16, 2 spins, 8 k, 160 bands, 5536 pw | 58 s, 33.5 steps, 140 H/band | 304 s, 33 | 369 s, 32, 612 H/band | 126 s, 32.5 |
  | ultrasoft Au32, 8 k, 224 bands, 7712 pw | 17.1 s, 10, 38 | 84 s, 9 | 112 s, 11, 117 | 50 s, 10.5 |
  | Si216, 1000 bands, 1 k, 8 Ha, 30976 pw | 39 s, 9, 21 | 203 s, 10 | 76 s, 11, 84 | 48 s, 11 |
  | Si216, 1000 bands, 1 k, 10 Ha, 43264 pw | does not fit (22.3 GiB) | does not fit | 246 s, 11, 94 | 225 s, 11 |
  | Si512, 1100 bands, 8 Ha | 44.8 GiB | 44.8 GiB | 36.0 GiB | not run |

  - **N_b = 1000 is CheFSI's case against double-precision LOBPCG** (2.7 times faster on Si216 with four
    times the H applications: LOBPCG's Rayleigh-Ritz of 3 N_b dominates), and it runs where LOBPCG's ten
    blocks do not fit the 20 GiB card. Against the mixed-precision LOBPCG it is still 1.2 times slower
    at 8 Ha.
  - The single-precision filter takes 2.9 times off PAW Fe16, 2.2 off Au32 and 1.6 off Si216 at 8 Ha,
    but only 9% at 10 Ha: what is left is the double-precision Rayleigh-Ritz step (orthonormalisation,
    Gram matrix and three rotations of 1000 x 1000 x N_pw), on a card whose double precision is a
    fraction of its single. Next for this track: that step with single-precision tall products (the
    mixed LOBPCG tail's direct Gram and update), and a timing on an A100, where double precision is half
    of single and the balance differs.
  - Below 1000 bands LOBPCG in mixed precision stays the default: 2 to 3 times faster than CheFSI.

### The stress suite on the committed tree (30 Nov 2026, day; `f920ba3`)

- **Tier 3** (leto, 62 s): Al(100) 22 steps, Pt(111)+CO 39 steps (60 s): as before, both above the gate
  of 20.
- **Tier 2** (murphy, 1032 s): 46 of 48. Both failures are `lifepo4_u`:
  - "at least 8 operations": a wrong bound in the suite. Pnma does not reduce the 1x2x2 mesh (each of
    its four points is its own star), and the engine drops the operations of a mesh they do not reduce.
    The finder and spglib agree on 8 operations. The bound is now 1 (`1e9221c`).
  - the finite-difference check: the sheared, displaced cell (the suite's draw) did not converge in 300
    steps. Probes on that cell (murphy, suite tolerances, 300 steps at most):

    | variant | result |
    | --- | --- |
    | the suite's settings | not converged (564 s) |
    | alpha_mag 0.5; alpha 0.2; alpha 0.1; history 12; smearing 0.01 | not converged |
    | double precision throughout | not converged (1798 s) |
    | smearing 0.02 | not converged, another state (m = 15.94, 9 mHa higher) |
    | eig_iter 6 | 253 steps |
    | fixed_moment 16 | 170 steps (313 s) |
    | fixed_moment 16 and eig_iter 6 | 190 steps |

    The runs that fail end within 0.1 mHa of the converged energy (-820.99830640 Ha) and with m = 16.000:
    the density switches between nearly degenerate arrangements of the minority d electrons. Another
    draw of the displacements converged in 121 steps with the suite's settings, and 191 at alpha_mag 0.3;
    with alpha 0.2 and alpha_mag 0.3 it sat 5 mHa higher after 200 steps. The suite now fixes the moment
    at 16 for this case. The draw of a case no longer depends on which cases are selected (its place
    within its tier), so `--case` reproduces the `--tier` run.
  - **Rerun with the moment fixed** (`3e71c7f`, murphy): the sheared cell converges and its forces are
    made, but one of the displaced or strained cells of the difference quotients again does not
    converge in 300 steps (1830 s): 5 of the case's 6 checks, so tier 2 stands at 47 of 48. Not solved.
    Tiers 1 and 4 on the same tree: 78 of 78 (251 s; tier 4's draws differ from the earlier run's, which
    counted cases across tiers 3 and 4).
  - What this case wants is the blueprint's fallback, direct minimisation, which does not yet take a
    U or a smearing (section 11).

### Direct minimisation with U, the Al/SiO2 case, tier 5's first slice (30 Nov 2026, evening)

Full suite on the tree: 603 passed (leeloo).

- **Direct minimisation with DFT+U** (`scf_direct.cu`; norm-conserving, fixed occupations). The
  occupation matrices are those of the vectors at every evaluation, E gains E_U(n) and H the Hubbard
  potential of n. Tests: LiF with U on F 2p, real vectors at Gamma and 2x2x2 k-points, against the SCF
  (energy 2e-9 Ha per atom, forces 2e-6, E_U 1e-8); triplet O2 with U on O 2p at a fixed moment (7 and 5
  occupied bands). The PseudoDojo oxygen needs 40 Ha there: at 22 Ha not even its SCF converges.
- **LiFePO4 with U, the cell the SCF does not converge** (the suite's draw; leeloo, fixed occupations at
  moment 16, the suite's tolerances):

  | run | result |
  | --- | --- |
  | SCF, fixed occupations | not converged in 300 steps; the occupied set switches (gap -0.03 eV), E 67 mHa too high |
  | direct_min = 2, 400 iterations | E 1.2e-9 Ha above the minimum, gap 0.109 Ha, not yet within the tolerances (584 s) |
  | direct_min = 1 after 40 SCF steps, 400 iterations | 1.3e-4 Ha above |
  | direct_min = 2, 1500 iterations | converged after 1059 iterations (1565 s): E = -820.9983064014 Ha, the energy of the fixed-moment SCF with smearing (170 steps, 313 s) |

  The fallback does what the blueprint wants it for: a monotone descent to the ground state where the
  mixed SCF wanders or switches levels. It is five times slower than an SCF that happens to converge,
  and its last digits are slow (660 iterations for the last 1e-9 Ha). The suite's finite-difference
  check would need nine such runs (4 h): the case stays as it is, failing, in tier 2. Smearing is not
  taken (the occupations would have to become variables); for this insulator fixed occupations suffice.
- **Al/SiO2** (`al_sio2` in tier 3): six layers of Al(100) in a 2x2 surface cell on one cell of ideal
  beta-cristobalite along [001], a superlattice without vacuum, 36 atoms, unrelaxed. The oxide's square
  (5.06 A) is strained by 13% onto the metal's (5.71 A) at constant volume; a lattice-matched pair (5 Al
  cells on 4 of the oxide) would hold several hundred atoms. 4x4x1, cold smearing 0.01: **20 SCF steps**
  (murphy, 29 s), at the gate of "fewer than 20" and so counted as failed by one step.
- **Tier 5** (`tools/acwf.py`; the reference data downloaded with the owner's yes). ACWF's protocol:
  seven volumes from 94 to 106%, PBE without spin, k-spacing 0.06 1/A, Fermi-Dirac 0.0045 Ry, a
  Birch-Murnaghan fit, nu against the all-electron average. PseudoDojo NC SR 0.4 standard at 50 Ha (60 for
  the 3d metals). First slice, 10 elements (murphy):
  - 22 equations of state of 8 elements ran (54 to 160 s each, 816 to 5728 k-points): median nu 0.142,
    36% below 0.10, 77% below 0.33. Si 0.03 to 0.08, Li 0.07 to 0.13, Ti (SC) 0.02, C diamond 0.05, Na 0.12 to
    0.19, Mg 0.20 to 0.24, Al 0.23 to 0.35, C's metallic phases 0.42 to 0.52. The deviations are in V0
    (Al -0.34%, C +0.5%), and the engine's energies agree with QE's for the same files to 1e-7 Ha (G5):
    these are the data sets' numbers rather than the engine's, but that is an inference, not yet
    checked against QE on these cells.
  - **78 cases did not fit the card.** The engine holds every k-point in VRAM, and ACWF's meshes at these
    cutoffs ask for 22 to 220 GiB (all the oxides: X2O 62, XO 42, X2O3 143, XO2 52, X2O5 220, XO3 49 GiB
    for Cu). Tier 5 as the blueprint states it needs either k-points in batches that are not all
    resident (not built; the blueprint's own design is 100% resident) or a much larger card. A second
    slice at a spacing of 0.10 1/A (a deviation from the protocol; 8 of the 10 structure types then
    fit) is running.
  - The table has 72 elements, the JTH PAW table about as many: the blueprint's 96 are out of reach
    with the data sets at hand whatever the engine does.
  - **The slice at 0.10 1/A** (murphy, the same 10 elements, resident): 82 equations of state, 18 did not
    fit (X2O3 and X2O5); median nu 0.168, 27% below 0.10, 73% below 0.33. Its metals are not to be
    trusted: Cu comes out at nu 1.4 to 2.2 with V0 off by -1.7% (BCC) and +2.0% (FCC), Li at 0.50 to 0.69
    where the protocol's mesh gave 0.09 to 0.13, and Li-X2O3's fit leaves 6 meV. A looser mesh with a
    Fermi-Dirac width of 0.0045 Ry is noise, read so from the opposite signs between phases; the run at
    0.06 that would confirm it was not made (below). The insulating oxides are 0.02 to 0.45.
  - **Tier 5 is not run in full, by the owner's decision of 30 Nov.** ACWF verifies codes and
    pseudopotential tables against all-electron results on artificial cubic crystals; it is not a data
    set of the machine-learned potentials the engine labels for, and what it measures here is mostly
    the table, not the engine (whose energies, forces and stresses are gated against QE and finite
    differences). The run of the 78 cases with k-point windows was queued behind the other session's
    workstation jobs and cancelled before it started. `tools/acwf.py` and the 104 results stay
    (`/mnt/homes/zwingel/loupdft/acwf/results_dojo04*.json`); its use from here on: a slice over the
    elements of a labelling campaign, to choose between pseudopotential tables.

### k-points in windows (30 Nov 2026, night; `56127c3`)

The owner's answer to tier 5 not fitting the card: "Yes go ahead" with k-points that are not all resident.
Full suite: 608 passed (leeloo).

- **What it is** (`k_window`, `src/solvers/kwindows.*`). The wavefunctions of all k-points live in host
  memory; the device holds a window of consecutive k-points. The basis of the window is a view of the
  full basis's device arrays that moves (`PwBasis::move_window`), the projector table is rebuilt for it
  (`NonlocalProjectors::rebuild`), and the solver (LOBPCG, double precision), the Hamiltonian and the
  density builder have the window's size. An SCF step is two passes: the eigensolve per window, then,
  with the occupations of all k-points, the density (and tau) per window. Device memory grows with the
  number of k-points only through the basis arrays (36 bytes per plane wave and k-point). The last
  window starts at nk - n: its overlap is solved twice and counted once.
- **What it gives up.** Energies only: forces, stress, restarts from wavefunctions, DFT+U, ultrasoft and
  PAW data sets and direct minimisation are refused with it. Two uploads and one download of every
  vector per SCF step, and no single-precision phase.
- **Check** (tests/test_kwindows.py): Si (36 k-points), fcc Al with Fermi-Dirac smearing, spin-polarised
  LiF with r2SCAN, in windows of 1, 3, 4 and nk - 1 against the resident run: energy within 1e-9 Ha,
  eigenvalues and occupations 1e-7. A window of at least nk is the resident mode.
- **Use.** Built for the ACWF meshes, which then were not run (tier 5, above): tested, but with no
  production run behind it, and no timing on a workstation.
- **Step counts.** The same 13 steps as the resident run on Si from a random start (windows of 1 and 3).
  A second SCF on the same system took 13 / 14 steps with windows of 3 and 28 / 16 with windows of 1,
  against 13 resident (local card, counts only): each window stops its solve at its own residual, so
  the k-points are less evenly converged than when they iterate together. Not looked into further.

### Ensemble direct minimisation, the tau floor, r2SCAN's alpha below 0 (1 Dec 2026)

- **Ensemble direct minimisation** (`src/solvers/scf_direct_ensemble.cu`, `direct_min` with a smearing or
  with ultrasoft or PAW data sets; Freysoldt, Boeck and Neugebauer, PRB 79, 241103). The variables are the
  bands X (S-orthonormal under an overlap) and a Hermitian matrix eta per k-point and spin; the
  occupations are those of eta's eigenvalues, Y = X U. The free energy F (with -TS, E_U and E_PAW(B)) is
  minimised by Polak-Ribiere CG on the exact gradient R diag(f) U^H, the direction made of R U^H (the
  bands about the Fermi level barely moved with the fillings in it), and eta's direction Hs - eta. One
  trial point gives the bands' and eta's slopes apart, and each takes its own secant step (one shared
  step zigzagged between 0.65 and 1.7 on fcc Al4). eta starts from X^H H X at the SCF's last potential.
  With an overlap, <T> + D0 . B is taken with D0 alone and H with D = D0 + int V Q (+ D1). Fixed
  occupations under an overlap take this path with no smearing.
  - Tests (`tests/test_direct_min.py`, to a density error of 1e-7: the band gradient levels off near
    2e-7): fcc Al4 with Gaussian, Marzari-Vanderbilt and Fermi-Dirac smearing (energy 2e-9 Ha per atom,
    Fermi level 1e-6, forces 1e-5, stress 1e-6), spin-polarised at a fixed moment, PAW Si2 with PBE
    (500 iterations: |G| falls tenfold per 100) and with r2SCAN (the cores' tau kept: 280 iterations; 156
    without it, but that cell's reference SCF lost LOBPCG's rank on murphy), the ultrasoft gold pair with
    cold smearing.
  - When even the steepest preconditioned direction rises (the preconditioner acts on R U^H, the slope is
    R diag(f) U^H's, and in X's basis their product need not be positive), the step falls back to the plain
    gradient and drops eta's part if that rises. r2SCAN PAW Si2 with the cores' tau ended there after 35 to
    50 iterations before.
  - Spin-polarised PAW Fe2 with a Gaussian of 0.05 Ha (PBE) was left at a density error of 3.5e-5 after
    400 iterations: eta took steepest-descent steps while the bands were conjugated, and the two steps
    alternated (eta 0.06, 0.22, ...; the bands' Polak-Ribiere beta 10 to 50 every other step). The moment
    moves through eta. **Since 1 Dec 2026 eta's part is conjugated too** (Polak-Ribiere with its own beta,
    in the metric eta's slope defines), and Fe2 converges in 171 iterations to 1e-10; it is in the overlap
    tests (`fe2_paw_spin`), and the other direct-minimisation tests pass unchanged.
- **r2SCAN's alpha below 0** (`xc_tau_alpha_reg` in `xc_functional.hpp`). Under ultrasoft and PAW data sets
  the grid's rho carries the augmentation (compensation) charge and its tau does not, so tau < tau_W and
  alpha < 0 there, where r2SCAN's interpolation (a polynomial in alpha) runs off: PAW Si2 with r2SCAN and
  no core tau diverged its SCF and stalled the direct minimisation at |G| = 2e-4. Quantum ESPRESSO refuses
  meta-GGAs with ultrasoft or PAW data sets outright (`setup.f90`: "Meta-GGA not implemented with
  USPP/PAW") and has no direct minimisation for plane waves, so it offers no recipe. VASP keeps the
  compensation charge and regularises z = tau_W / tau smoothly towards 2 (Sun, Marsman et al., PRB 84,
  035117 (2011), Eq. 19). That form moves tau at z = 1 already (3.8e-4 of the energy density against
  Libxc at points that keep the bound), and a bound on z does not bound alpha where tau_W >> tau_unif (a
  cap at z = 3 still blew the SCF up). Built instead: alpha_reg = alpha for alpha >= 0, c tanh(alpha / c)
  below (c = 1; C2 at 0), with the chain rule into rho, sigma and tau, the same kernel in the PAW spheres
  so that the change cancels for complete partial waves. Nothing changes where the bound holds (the Libxc
  comparisons are unchanged; a finite-difference test covers the derivatives below the bound). With c = 0.1
  the minimisation converged too but the SCF wandered for 300 steps; with c = 1 the SCF converges in 68.
  Without the cores' tau the energy of such a cell depends on c (Si2: -50.654 Ha at 1, -49.790 at 0.1):
  much of it lies where alpha < 0. With the cores' tau (the default) Si2 moved by 1e-6 Ha. For labels with
  r2SCAN on PAW, keep the cores' tau.
  The regularisation is on only for ultrasoft and PAW data sets (`XcGrid::set_alpha_reg`, set where the
  augmentation is built) and in the PAW spheres; `mgga_alpha_reg = 1` turns it on for norm-conserving
  cells too (default -1). Norm-conserving cells keep the bare kernel: their tails and
  unresolved core taus dip below tau_W as well, and the regularisation (also from a knee at alpha = -0.5)
  changed them: LiF with r2SCAN at 14 Ha gave a k-window SCF that no longer converged and a phonon symmetry
  check that failed, and H2's v_tau no longer diverged. The point-kernel test hooks take the switch
  (`alpha_reg`).
- **The tau floor** (`xc_tau_floor` in `xc_functional.hpp`): tau below t0 = 1e-4 c rho^(5/3) becomes
  t0 exp(tau / t0 - 1), smooth to first order at t0, with the chain rule into v_rho and v_tau. The hard
  clamp it replaces made tight SCFs stall and the energy rough in the positions (forces 1.5e-4 off).
- **PAW one-centre core tau follows `mgga_core_tau`**: with the grid's core tau off and the spheres' on,
  r2SCAN on PAW Si2 diverged in four SCF steps; now both drop it together.
- `ldft_system` warns, for meta-GGAs with the core's tau, when a species' core tau is not resolved at
  ecut_rho (Si JTH PAW needs 171 Ha). Below that cutoff the SCF slows (the unresolved core tau dips under
  the floor in places): LiF with r2SCAN at 10 to 18 Ha took 300+ steps with U, 24 against 19 in the
  search-direction test, and a phonon displacement did not converge. Those three tests built with
  `mgga_core_tau = 0` until the smoothed model core tau (section 5, 1 Dec 2026) made them converge with the
  default; for ultrasoft and PAW labels, use the cutoff the warning names.
- Full suite on the tree (murphy, `e424953`): 618 passed, the three LiF r2SCAN cases above failed, and they
  pass with `mgga_core_tau = 0`. The alpha regularisation does not rescue them with the cores' tau (the
  unresolved core tau, not alpha < 0, slows those SCFs).

### The plan's open items (1 Dec 2026, afternoon and evening)

The precision programme of the second review, the stress suite's gaps, the four PAW regimes and the
throughput items, in that order. Commits `dd150c8` to `1b7cb0b`; workstation figures from leeloo, leto and
murphy (RTX 4000 Ada, `sm_89`).

**Precision programme (all four items done)**
- **Final residual at the output density** (`dd150c8`, `src/solvers/scf_check.cu`): after a converged run
  the Hamiltonian is rebuilt from the output density, tau, becsum and Hubbard occupations and the
  occupied bands' residual measured there (`final_residual`, on by default; `final_orthonormality` the
  bands' departure from S-orthonormality); the input potential is restored for forces and stress. It
  found ultrasoft Au2's bands 1e-9 to 1.2e-7 off S-orthonormal after the mixed tail's single-precision S T
  updates (double precision: 5e-15); every solve with an overlap now ends with an exact
  S-orthonormalisation.
- **Scorecard** (`tools/scorecard.py`; leeloo, `a508492`): five random starts of each label-like cell.

  | case | failed starts | steps | raw net force | final residual | orthonormality | translation dE / dF |
  | --- | --- | --- | --- | --- | --- | --- |
  | Si16 PBE | 0/5 | 13-16 | 8.2e-07 | 7.5e-08 | 4e-15 | |
  | LiF r2SCAN | 0/5 | 10 | 1.1e-03 | 2.2e-07 | 4e-15 | |
  | triclinic SiO PBE | 0/5 | 13 | 2.7e-04 | 4.6e-08 | 3e-15 | |
  | Fe2 spin PBE | 0/5 | 13-15 | 6.3e-07 | 2.7e-07 | 7e-15 | |
  | Si2 PAW | 0/5 | 14-18 | 9.4e-05 | 9.0e-08 | 1e-15 | |
  | Au2 ultrasoft | 0/5 | 12-14 | 2.8e-05 | 1.2e-07 | 5e-15 | |
  | H2O PBE | 0/5 | 13-14 | 2.5e-05 | 5.9e-08 | 4e-15 | 7.7e-07 Ha/atom, 9.9e-05 Ha/Bohr |
  | CH4 r2SCAN | 0/5 | 12-13 | 3.1e-06 | 7.6e-07 | 3e-15 | 2.5e-07 Ha/atom, 1.0e-05 Ha/Bohr |

  The net forces are the raw sums (no correction is applied); LiF's 1.1e-3 is its under-resolved model
  core tau at 18 Ha (section 5), SiO's and Si2 PAW's the egg-box of their cores.
- **The core-tau convention for r2SCAN, qualified** (`tools/core_tau_reference.py`): nine diatomics with
  core-corrected species against all-electron r2SCAN (PySCF, large Gaussian basis); the deviation beyond
  the PBE baseline of the same pseudopotentials. The default (`mgga_core_tau = 1`, the core's tau in the
  functional) gives mean |d r_e| 2.53 mBohr and mean |dk/k| 1.13%; without it 5.06 mBohr and 1.38%. The
  default stays.
- **r2SCAN in vacuum below a density error of 1e-8**: a meta-GGA cell with no material across it (a
  molecule) leaves single precision after the first step; H2 went from 112 steps to 25 at rtol 1e-9, CH4
  21; tests/test_mgga.py converges the r2SCAN molecules below 1e-9.

**Stress-test suite**
- Tier 2, LiFePO4 with U: **passes, 7 of 7** (murphy, `22d7410`, 3730 s): forces against
  the 5-point difference within 1.1e-10 Ha/Bohr, stress within 2.7e-11 Ha/Bohr^3. The displaced cells start
  from the reference state (set_positions on one System, `a508492`), and the strained cells from it by
  `System.adopt`, which now carries DFT+U systems (`0d00404`: the Hubbard occupations of the carried
  wavefunctions start the potential). Cold, a strained cell had not converged in 300 steps.
- Tier 3 (leto, default tolerances; steps at `eig_iter` 4 / 5 / 6): Al(100) 23 / 18 / 14, Al/SiO2
  23 / 20 / 20, Pt(111)+CO 39 / 39 / 39. `eig_iter_slab` (`71d4c9a`) applies the larger count to smeared
  cells with vacuum whose material spans the cell (tests/test_eig_iter_slab.py: engaged on a slab, bulk
  Al unchanged). Pt(111)+CO under mixing variants (leeloo): `mix_ldos` 39,
  `mix_alpha` 0.3 47, `mix_history` 12 34, smearing 0.02 Ha 34 (another free energy), `eig_iter` 6 39.
  Evening (leeloo): alpha 0.15 with history 12 59 (the cathode's setting does not carry over), alpha 0.2
  history 12 eig_iter 6 56, history 12 eig_iter 6 34; tighter eigensolves (`eig_tol_factor` 0.03 / 0.01,
  `eig_iter` 8 / 10, history 12) 35 to 36, and with smearing 0.02 30. The eigensolver's accuracy is not
  what holds Pt+CO above the gate.
  **The gate of 20 steps is still missed by all three cases** (best: Al(100) 14 with `eig_iter_slab` 6,
  Al/SiO2 20, Pt+CO 34). `eig_iter_slab` stays off by default: it leaves Pt+CO's steps where they are and
  adds H applications to every one of them; the Al slabs gain from it.

**The blueprint's four PAW regimes** (`tools/regimes.py`): **not run at full size: no card at hand holds them.** The
  arena estimates are 60 GB (R1), 94 GB (R2), 95 GB (R3A) and 117 GB (R3B; CheFSI: 54 to 112 GB), against
  the workstations' 20 GB and Colab's 40 GB A100. Reduced versions on leeloo (`regimes.py --small`,
  `22d7410`), with the estimate against the arena's high water:

  | regime, reduced | size | SCF | estimate / high water |
  | --- | --- | --- | --- |
  | R1: NiO AFM-I, r2SCAN PAW, 4x4x4 k (18 irreducible) | 16 atoms, 135 bands | converged, 16 steps, 65 s; forces and stress 1.3 s | 17.6 / 9.5 GB |
  | R2: Pt(111) 2x2x5 + 15 A vacuum, PBE PAW + D3 | 20 atoms, 4 k | converged, 31 steps, 38 s; D3 0.16 s (CPU) | 6.6 / 4.4 GB |
  | R3A: LiCoO2 2x2x2 less one Li, PBE PAW, Gamma | 95 atoms, 537 bands | converged, 49 steps, 44 s; forces and stress 0.4 s (`a038d72`) | 6.8 / 3.0 GB |
  | R3B: the same, r2SCAN PAW | 95 atoms | converged, 53 steps, 80 s; forces and stress 0.8 s | 8.4 / 4.0 GB |
  | R3A at 4x2x2 less one Li (murphy, `arena_mb` 18500) | 191 atoms, 1074 bands | converged, 54 steps, 228 s; forces and stress 1.0 s | 24.7 / 9.6 GB |

  The high water is 40 to 67% of the estimate. By it the full R1 needs about 32 GB (Colab's A100 would
  hold it with an explicit `arena_mb`), R2 about 60 GB, R3A and R3B 40 to 60 GB: an 80 GB card. The
  reduced R3A and R3B first did not converge in 80 steps (Gaussian smearing 0.005 Ha on a cathode with a
  Li vacancy, Co 3d). They are slow, not stuck (leeloo and murphy, 1 Dec evening, 150 steps allowed):

  | setting | R3A steps | R3B steps |
  | --- | --- | --- |
  | defaults (automatic alpha, history 8) | 128 | 127 |
  | `mix_ldos` 1 | 128 (already on) | 127 |
  | history 12 | 74 | 72 |
  | alpha 0.2 | 64 | 67 |
  | alpha 0.2, history 12 / 20 | 65 / 80 | |
  | **alpha 0.15, history 12** (now the regimes' setting) | **49** | **53** |
  | alpha 0.1, history 12 | 55 | |
  | smearing 0.01 Ha (another free energy) | 51 | 47 |
  | spin-polarised, start moment 0.2 / 0.05 on Co | diverges from step 3 (F jumps by 2e4 Ha), not converged in 150 | not converged in 150 (\|m\| 78) |

  The non-spin state is the regimes' (the blueprint asks no moment of LiCoO2); the spin-polarised start
  is unstable at the default magnetisation mixing (`mix_alpha_mag` 1.0) and was not pursued. The full R3A (383 atoms, 2149
  bands, 89056 plane waves; estimate 95 GB) was tried in a 19.5 GB arena on murphy with CheFSI, since by
  the 191-atom high water (39% of its estimate) it might fit: the System built, but no SCF step had
  finished after 115 minutes, the GPU at 100% load and 52 W (a single-block kernel, not the 130 W of real
  work; ptrace is closed on murphy, so where is not known). Stopped as stalled (the owner had asked for
  the workstations back). Open: why CheFSI at 2149 bands stalls (the 95- and 191-atom runs use LOBPCG), and the full
  sizes on an 80 GB card.

**Throughput**
- **CUDA Graphs** (`a508492`, `cuda_graphs`, off by default): the H product is captured as a graph the
  second time it meets the same arguments and replayed from then on. Same steps, energies and forces on
  k-points, real Gamma, r2SCAN, PAW, ultrasoft and DFT+U (tests/test_cuda_graphs.py). Timing (leeloo,
  four alternating runs each):

  | cell | off | on | change |
  | --- | --- | --- | --- |
  | Si2, 4x4x4 | 0.153 s | 0.151 s | -1.3% |
  | Si16, 2x2x2 | 1.158 s | 1.129 s | -2.6% |
  | LiF r2SCAN, 2x2x2 | 0.045 s | 0.045 s | -0.3% |
  | H2O, Gamma | 0.191 s | 0.191 s | -0.1% |
  | CH4 r2SCAN, Gamma | 0.250 s | 0.249 s | -0.2% |
  | Si2 PAW | 0.255 s | 0.257 s | +0.9% |
  | Au2 ultrasoft | 0.103 s | 0.103 s | -0.1% |

  The launches of one H product are not where these cells lose time; the host's reads between the
  solver's steps (eigenvalues, small factorisations) are, and they stay. Off by default.
- **Several structures in one launch** (`9643a17`, `System::label_packed`): frames of one cell (same
  atoms, cutoff, k-points, bands) as channels of one Hamiltonian. The projector table holds a block of
  k-points per frame (`NonlocalProjectors::set_channels`), so one strided batched product applies every
  frame's projectors; one batch of transforms applies the local potentials, one LOBPCG solve covers all
  frames' bands and one pass builds all densities. Per frame: ionic fields, potential, occupations with
  its own Fermi level, Anderson mixer, energy, forces. Convergence per frame as ScfDriver's (density,
  energy, tau, and the frame's own weighted eigenvector residual, `Lobpcg::residual_norms`; repeated
  solves at a fixed potential when the residual lags). Norm-conserving, one spin, complex wavefunctions,
  without symmetry, Hubbard term or k-point windows. tests/test_label_packed.py: energies within 1e-8 Ha
  and forces within 1e-6 Ha/Bohr of single-frame systems (LiF PBE on k-points, smeared Si, Si r2SCAN at
  Gamma). Timing: (leto, `22d7410`, ms per frame with forces, median of three; H
  applications in brackets; "restarts" moves one system from frame to frame, "fresh" builds one per frame):

  | cell | frames | packed | restarts | fresh |
  | --- | --- | --- | --- | --- |
  | Si2, 2x2x2 k | 4 / 16 | 104 (9216) / 86 (31744) | 48 / 42 | 57 / 55 (33728) |
  | LiF r2SCAN, 2x2x2 k | 4 / 16 | 71 / 66 (35584) | 40 / 38 | 57 / 56 (33872) |
  | H2O, Gamma | 4 / 16 | 2801 / 1062 (5376) | 186 / 181 | 266 / 267 (5776) |
  | CH4 r2SCAN, Gamma | 4 / 16 | 3875 / 1501 (6784) | 267 / 251 | 357 / 362 (6312) |

  The packed SCF does the same H applications as separate ones and is slower in time: per step each
  frame's potential, energy, occupations and mixing run one after another with host reads between them
  (the molecules' large boxes make these the bulk of a step: 2.8 s per frame at 4 frames, 1.1 s at 16).
  A packed path that wins needs those per-frame steps batched as well (one potential and one mixer over
  all frames); not built. The item stands as built and
  measured, not as a speed-up.
  - Found on the way: one random r2SCAN LiF frame at 20 Ha (seed 3, displacements of 0.01 of the cell)
    stalls at an eigenvector residual of 4e-8 for 150 steps in the ordinary SCF as well; and LiF at 20 Ha
    gives forces 4e-5 Ha/Bohr apart from two converged states 7e-10 Ha apart (the unresolved core tau:
    its forces meet the energy's differences only to about 5e-5 there, finite differences included).
- **Real-space projectors** (`5921c92`, build-time `rs_projectors`, `rs_mask`): Gamma, real
  wavefunctions, norm-conserving. King-Smith's construction with a Gaussian mask: water at 35 Ha within
  4e-6 Ha/atom and 7e-5 Ha/Bohr of the reciprocal projectors at 2.5 times the cutoff radius (sharp band
  limit: a plateau of 4e-4 Ha/atom; a cos^2 taper of the q cut-off biased the energy by 1e-2 to 2e-1).
  Timing (`tools/bench.py --no-profile`, leeloo, ONCV Si at 15 Ha, mixed precision, second of two runs):
  Si64 0.93 s -> 11.0 s, Si216 11.0 s -> 122 s, at the same steps; energies 3e-5 and 4e-5 Ha/atom off the
  reciprocal projectors (Si's projectors need more than 2.5 cutoff radii at this mask). The gather and
  the atomic-add scatter, one pass per pair of bands over every sphere point, cost ten times the
  reciprocal GEMMs, which the tensor cores run near their peak at these sizes. Off by default; a
  competitive version would need the band pairs batched into the sphere loops (a GEMM over the sphere
  points per atom) and is not built.
- **The search directions on metals** (`5cbc563`): `precond = 1` with a smearing and d- or f-block species
  uses the Hamiltonian's diagonal from the first solve. H applications: bcc Fe 10368 -> 8064, fcc Ni
  20592 -> 14664 (16 -> 15 steps), the bench's Fe 8288 -> 6944; sp metals (Li54, 3106 with the guard)
  keep the kinetic form until the residual is small.
- **r2SCAN once per symmetry orbit** (`b69b1e0`, `xc_orbits`, default 1): the operations that map the
  density grid onto itself give orbits of points (built once on the host); the functional runs on one
  point per orbit, energies weighted by orbit size, scalar derivatives scattered back, the divergence
  vectors from each point's own gradient. Used below 0.8 orbits per grid point. PBE, r2SCAN, spin Fe and
  PAW agree with the plain evaluation to 1e-10 (tests/test_xc_orbits.py).
- **Projector work only for the atoms that moved** (`d7a95ef`): `NonlocalProjectors::update` rewrites
  the columns of the atoms whose positions changed since its last update (tests/test_moved_projectors.py:
  NC, PAW and DFT+U give the energies and forces of systems built at the new positions).
- **A localised representation for large gapped cells, measured** (`84ebf6e`, `tools/localise.py`): the
  occupied bands of converged Gamma cells rotated into SCDM orbitals (Damle, Lin and Ying), each cut to a
  sphere of radius R, the density and tau of the cut orbitals against the exact ones (leto; PBE, Gamma;
  drho = int |rho_R - rho| / N, dtau relative; "cell" is the fraction of the cell one orbital holds):

  | R (Bohr) | LiF64 (9.1 eV gap, 25 Ha): cell / drho / dtau | Si64 (0.7 eV, 12 Ha) | Si216 |
  | --- | --- | --- | --- |
  | 4 | 0.077 / 4.0e-3 / 8.4e-3 | 0.031 / 9.1e-2 / 1.0e-1 | 0.009 / 9.7e-2 / 1.0e-1 |
  | 6 | 0.257 / 6.2e-4 / 4.6e-4 | 0.104 / 2.8e-2 / 6.6e-2 | 0.031 / 3.4e-2 / 7.2e-2 |
  | 8 | 0.603 / 7.8e-5 / 1.2e-4 | 0.251 / 1.3e-2 / 1.3e-2 | 0.074 / 1.8e-2 / 1.4e-2 |
  | 10 | 0.907 / 7.0e-6 / 2.3e-5 | 0.485 / 4.3e-3 / 5.7e-3 | 0.144 / 7.3e-3 / 8.2e-3 |
  | 12 | | 0.764 / 1.5e-3 / 4.3e-3 | 0.250 / 4.2e-3 / 4.5e-3 |
  | 14 | | 0.939 / 3.0e-4 / 2.1e-3 | 0.393 / 2.1e-3 / 1.8e-3 |

  The 512-atom Si cell and LiF216 do not fit the 20 GB card with complex wavefunctions (arenas of 81 and
  23 GB). For labels (density errors of 1e-5 to 1e-4) an orbital needs R of 8 to 10 Bohr in wide-gap LiF,
  60 to 90% of a 64-atom cell, and well beyond 14 Bohr in Si: cut orbitals use fewer points than the cell
  only from a few hundred atoms of a wide-gap material on, and never for the 64- and 216-atom cells of the
  ninth review's budget. Not built; the measurement stands for the item.
- **Tried and removed**: an eigensolver window about the Fermi level (`eig_fermi_window` 2, 4, 8: Al(100)
  23 steps at each, against 22) and extra eigensolver iterations for the bands about it (`eig_extend`).
  A tighter eigensolver tolerance (`eig_tol_factor` 0.03 and 0.01) left Al(100) at 22 and 23 steps.
  More iterations per step help the slab (`eig_iter` 5: 18 steps and 34560 H applications; 6: 14 steps,
  24480) and not the bulk spin metals (bcc Fe 14 -> 13 steps with more applications, fcc Ni and AFM NiO
  unchanged).

### Downstream use: the NaMOCl4 r2SCAN audit (5 Dec 2026)

ResearchModule's NaMOCl4 study (NaNbOCl4/NaTaOCl4 glasses; `Experiments/NaMOCl4_Structure/FINISH_PLAN.md`
there) labels about 200 frames with r2SCAN to audit MACE MH-1. This section records what that use measured
and what it asks of LoupDFT. Build `8b46e43`. Settings: SG15 ONCV 1.2 (no core correction), 45 Ha, LOBPCG,
real wavefunctions at Gamma. d4, d8 and d12 mean `ecut_rho` of 180, 360 and 540 Ha. Times are cold-start SCF
plus forces and stress. Cards: RTX 4000 Ada 20 GB (leeloo, murphy), RTX A4000 16 GB (trillian, coraline),
and an A100-SXM4-80GB on Modal.

**Memory and time per label.** "Estimate" is the arena estimate; "high" is the measured high water.

| cell | grid | estimate / high (GB) | time |
| --- | --- | --- | --- |
| 28-atom I4/m NaNbOCl4, Gamma | d12 | 6.5 / 5.1 | 10 s (Ada) |
| 56 atoms (near-cubic I4/m supercell), Gamma | d12 | 17.1 / 12.3 | 44 s (Ada); 70 s (A4000, `arena_mb` 14000) |
| 56 atoms, Gamma | d8 / d4 | 13.6 / 8.9; 10.0 / 5.7 | 55 s; 48 s (A4000) |
| 56 atoms, one shifted k-point (complex) | d12 | 20.6–23.1 / about 16 | 111 s (Ada, `arena_mb` 19000) |
| 56 atoms, 2×2×2 shifted, time reversal (4 k) | d4 | 60 / — | 80 GB card only |
| 84 atoms, Gamma | d12 / d8 / d4 | 31.3 / —; 26.6 / 16.5; 21.2 / 11.6 | d8 124 s (Ada, `arena_mb` 19000); d4 144 s (A4000, 14000) |
| 112 atoms (Zhang SD19 NaTaOCl4), Gamma | d4 / d8 / d12 | 58.4 / 31.1; 67.0 / 38.8; 77.3 / 48.8 | 139 / 148 / 155 s (A100-80GB) |
| 112 atoms (SD20 NaNbOCl4), Gamma | d4 | 48.6 / 26.4 | 109 s (A100-80GB) |

- **The arena estimate is 1.4–2× the high water** at these sizes. 112 atoms at d12 peaks at 49 GB but
  reserves 77 GB. An explicit `arena_mb` runs the case where the estimate alone refuses it. A tighter
  estimate would by itself move 84 atoms at d8 onto 20 GB cards and 112 atoms at d4/d8 onto 40 GB cards.
- **Eigensolvers at 56 atoms (d12).**
  - Davidson's estimate is larger (18.1 GB), and one run hung at 100 % for more than 9 min; it was killed.
  - CheFSI matches LOBPCG to 0.03 meV/Å with a high water of 11.0 GB instead of 12.3, but takes 4× as long.
- **Same results across cards.** The A100 (`sm_80`, CUDA 13.2.1) against the Ada on the same 28-atom input:
  dE 1.1e-9 eV, max dF 2.1e-6 eV/Å, max d(stress) 2.3e-7 GPa, both in 22 SCF steps.

**Grid and k-points for these chlorides.**
- **Grid at 56 atoms, against d12:**
  - d8: forces 4.9 meV/Å RMS (max 24), energy 0.01 meV/atom, stress 0.002 GPa;
  - d4: forces 8.9 meV/Å RMS (max 43).
- **k-points in near-cubic 56-atom cells (heights about 10–11.7 Å), Gamma against one shifted point:**
  3.6–5.0 meV/atom, forces 11–16 meV/Å RMS, stress 0.16 GPa.
- **k-points in a 2×1×1 cell (16.8 × 10.0 × 8.1 Å):** 64 meV/atom, 288 meV/Å.
- **28-atom cell, against QE k333:**
  - Gamma: 49.5 meV/atom, 188 meV/Å;
  - one shifted point: −45 meV/atom;
  - 2×2×2: 0.6 meV/atom, 5 meV/Å.
- **NbOCl3 and TaOCl3 (3.8–4.0 Å axes) at Gamma:** about 1 eV/atom off.
- **The study's rule:** n_i = ceil(20 Å / h_i) points along each axis.
- **Consequence:** that rule puts every 56-atom label and every crystal label beyond one resident k-point, at
  23–102 GB.

**QE's r2SCAN stress is wrong; LoupDFT's is right.**
- **Setup:** the same pseudopotential files, FFT grids and k-points as QE 7.5 with libxc.
- **What agrees:**
  - r2SCAN energies agree to 0.0001 meV/atom and forces to 0.01–0.04 meV/Å RMS (I4/m Nb and Ta, NaCl,
    NbOCl3);
  - PBE agrees everywhere, stress included (≤ 1e-4 GPa), with a constant 0.03 meV/atom offset.
- **What does not:** the r2SCAN stress differs by 0.8–26 GPa.
- **Arbiter:** central finite differences of the energy (ε = ±0.002, d12).

  | cell, component | finite difference | LoupDFT | QE |
  | --- | --- | --- | --- |
  | NaCl xx | 0.811 | 0.773 | 10.34 |
  | NaCl xy | 0.167 | 0.169 | 0.171 |
  | I4/m NaTaOCl4 xx | −1.369 | −1.386 | 24.50 |
  | I4/m NaTaOCl4 xy | −0.290 | −0.289 | −0.087 |

  GPa, pressure sign throughout. QE's meta-GGA stress through libxc misses a large diagonal term, and part of
  the shear term for Ta. So QE is no stress reference for r2SCAN; vc-relax with it is invalid.

**What this asks of LoupDFT.** Neither item has been started.
1. **Forces and stress in `k_window`.** Today `k_window` keeps all k-points' wavefunctions in host memory but
   refuses forces and stress. The extension:
   - after convergence, one more pass over the windows: upload each window and add its kinetic, nonlocal and
     tau contributions;
   - the local, Hartree and XC parts already come from the density.

   Device memory would then scale with the window, not with nk. 56-atom cells at 2×2×2 (one complex k at d12
   is about 16 GB) and the crystal frames would fit the 20 GB cards, at roughly nk × the time of one k-point
   plus the transfers.

   Tests: windows of 1, 3 and nk − 1 against the resident run (Si, fcc Al with smearing, spin-polarised LiF
   with r2SCAN, rattled), forces to 1e-5 eV/Å and stress to 1e-4 GPa.

   Estimate: one to two days with tests.
2. **Bands tiled from host memory within one k-point**, like LoupMD's tiled mode. 112 atoms at one k-point
   needs about 49 GB. To fit a 20 GB card, the band blocks would have to stream through:
   - the Hamiltonian application;
   - the Rayleigh-Ritz and overlap products;
   - orthonormalisation;
   - the nonlocal projections.

   This is a refactor of the solver, not an add-on. Each SCF step would move tens of GB over PCIe; a guess, not
   measured, is 3–5× slower than an A100 holding everything. That is acceptable for single labels but not for
   relaxations.

   Cheaper first steps:
   - a tighter arena estimate (above);
   - LOBPCG with a band-blocked workspace (X, W, P per block instead of 3 × nbands);
   - CheFSI's smaller high water, if its 4× time can be recovered.

### Eigensolver edge cases: Davidson near the basis size, the mixed LOBPCG at the rounding floor (10 Dec 2026)

`tests/test_eigensolver_edges.py` runs every solver (LOBPCG mixed and double, Davidson, CheFSI mixed and
double) through exact degeneracies (diamond Si at Gamma), a basis barely larger than the search block, a
single band, one iteration (Ritz values above the exact ones), an unreachable tolerance (1e-17), and SCF
agreement on a smeared Al4 metal (all within 1e-8 Ha) and spin-polarised O2 (1e-7 Ha). Two failures, both
fixed (local 5060 Ti, correctness only):

- **Davidson with 2 nb close to the basis size** (Si, ecut 2 Ha, Gamma, 27 plane waves; the constructor
  allows 2 nb <= npw): 11 bands correct, 12 bands stalled at residual 2e-4 with orthonormality error 2e-4,
  13 bands orthonormality error 1.0 and eigenvalues 0.25 Ha off, without an error. A nearly dependent W
  sends orthonormalize() to its MRCQR / shifted tiers, which amplify what the two projections left of X;
  the Rayleigh-Ritz step assumes [X, W] orthonormal and the block drifts. Fix: while orthonormalize()
  returns a tier above 0 (at most three passes), project X out twice more and orthonormalise again. Now
  12 bands: 7 iterations, residual 7e-11, orthonormality 8e-15; 13 bands: 5 iterations, 9.5e-10, 4e-15;
  eigenvalues within 3e-15 of the dense ones. The ordinary path (tier 0) is unchanged.
- **The mixed LOBPCG asked for less than double precision resolves** (triclinic SiO, 12 bands, nconv 10,
  Gamma): every tolerance from 1e-10 to 1e-14 is fine; at 1e-15 and 1e-17 one of two random starts sat
  at residual 2e-15 for a hundred iterations, then one step lost the lowest band (residual 1.2, eigenvalue
  +1.95 Ha in place of -0.76) and the rise rule returned that block. Fix (`kFloorResidual = 1e-13`,
  `kFloorStall = 8`): below the floor the solve takes a snapshot of X, H X (S X) and the eigenvalues,
  allocated lazily and only when the arena has room, keeps the best block, stops after eight iterations
  without halving its best residual there, and restores the snapshot when it ends worse. Now seed 7:
  41 iterations, residual 1.1e-15; seed 8: 34-36, 7.4e-16; eigenvalues within 4e-15 at every tolerance.
  The SCF never asks for less than `eig_tol_floor` (1e-11), so SCF runs did not reach this.

Unchanged: tests/test_g5_eigensolver.py, test_search_directions.py, test_mixed_precision.py (61 passed with
the new file, 2 skipped: LOBPCG refuses 13 bands in 27 plane waves at construction, as designed).

## 10. Next stage (written 28 Nov 2026, evening)

### Ultrasoft, then PAW

State (28 Nov 2026, late): steps 1 to 5 below are built for energies and step 6's energy gate is passed;
forces are built and gated (`ea3ee4b`). Step 7, PAW, is built and gated since 29 Nov 2026 (below).
The stress is built and gated as well (28 Nov 2026, night), and symmetry-reduced k-points are allowed:
becsum of the irreducible wavefunctions is not symmetrised by itself, but its augmentation density is
added before the density is completed by the crystal's operations, and the augmentation charge, forces
and stress are linear in it and invariant or symmetrised afterwards (fcc Au on a 4x4x4 mesh and a
displaced pair equal the full mesh to 5e-9 Ha, 2e-7 Ha/Bohr, 5e-8 Ha/Bohr^3).
Not built for ultrasoft data sets: pseudised inner
augmentation functions (`nqf > 0`). (Meta-GGAs: built 30 Nov 2026.) The augmentation density is a plain loop over atoms and pairs per G
(7 ms a step for Si64). The mixed-precision tail with S, the screened D and augmentation stress as
matrix products, and real wavefunctions at Gamma came on 29 Nov 2026 (night; PAW section below).

Oracle: the local Quantum ESPRESSO. An ultrasoft file without PAW terms is on the PC
(`Au.pz-rrkjus_aewfc.UPF`, LDA PZ, shipped with QE): fcc Au with smearing is the first target, because the
overlap operator, the augmentation charges and the screened D_ij can be gated there without the on-site
terms. Then the JTH PAW data sets in UPF form (`~/loupdft_tables/jth11_paw_pbe_standard_upf`, 86 elements;
Si: 4 projectors, l_max_aug = 2, BESSEL shape, 2342-point logarithmic mesh), which QE reads as PAW.

1. Reader (`src/crystal/species.cpp`, mirrored in `loupdft/pyref/upf.py`): `PP_AUGMENTATION` (`PP_Q`,
   `PP_MULTIPOLES`, `PP_QIJL.i.j.l` with `q_with_l`, or `PP_QIJ` with `PP_QFCOEF` for the Au file),
   `PP_FULL_WFC`, `PP_PAW` (`PP_OCCUPATIONS`, `PP_AE_NLCC`, `PP_AE_VLOC`). The reader refuses these files
   today.
2. A density cutoff of its own: the density sphere and the FFT grid follow `ecut_rho >= 4 ecut` (ultrasoft
   charges need 8 to 12 times the wavefunction cutoff). First version: one dense grid for everything.
3. Q_ij(G) = sum_LM (-i)^L Y_LM(G) G(l_i m_i, l_j m_j, LM) q_ij^L(|G|): radial tables q_ij^L(q) (Bessel
   transforms to L = 2 l_max; `sph_bessel` and `real_ylm` go to l = 6, `Gaunt` is built and tested).
4. S = 1 + sum |beta_i> q_ij <beta_j|: `NonlocalProjectors` gets the q matrix; LOBPCG for the generalised
   problem (S-orthonormal blocks, residual H x - eps S x, projections with S x); the mixed solver's exact
   Gram terms become X^H S T and T^H S T.
5. Density: rho = sum f |psi|^2 + sum_ij becsum_ij Q_ij(r), becsum_ij = sum f <psi|beta_i><beta_j|psi>
   (symmetrised like the Hubbard occupations). D_ij = D0_ij + int V_eff Q_ij every SCF step.
6. Energy against QE to 1e-7 Ha/atom; forces (terms with dQ/dR and with eps dS/dR), stress.
7. PAW on top: on-site energies (radial integrals of Hartree and XC with the all-electron and pseudo partial
   waves, angular quadrature for the XC of non-spherical densities), their contribution to D_ij, the
   compensation charges' multipoles; r2SCAN on-site needs the on-site kinetic energy densities.

### PAW (29 Nov 2026)

Step 7 is built for LDA and GGA. `src/operators/paw.{hpp,cpp}` (PawOneCentre) ports Quantum ESPRESSO's
paw_onecenter.f90 (unchanged from 7.5 to 7.6). Hartree potentials are Numerov solutions on the logarithmic
mesh. Exchange and correlation run on a product grid of directions (Gauss-Legendre in cos theta, equal steps
in phi). The integrals use QE's Simpson weights: energies over the whole mesh, D over the projectors' range.
In the SCF:
- the mixed becsum gives D1 = dE_PAW/dB, which joins the screened D;
- the energy takes E_PAW of the output becsum and removes D1 . B_out from the band energy;
- becsum is mixed with the density as an auxiliary block of weight zero in the metric (QE's rho_ddot has no
  PAW term);
- a restart after a move starts from the last output becsum;
- forces and stress need only the symmetrised D1 in the screened D.
becsum and D1 are symmetrised with the site rotations of the projector harmonics, as the Hubbard occupations
are. The one-centre terms run on the CPU with the atoms in parallel (OpenMP), summed in the atoms' order.
DFT+U with PAW and ultrasoft data sets: below.

Gate (tests/test_paw.py). JTH 1.1 Si (PBE, the UPF form), displaced Si2, 2x2x2 k-points, ecut 15 Ha,
ecut_rho 60 Ha, against QE 7.6 with the same file and FFT grid:

| Quantity | Difference |
|---|---|
| energy | 1.9e-8 Ha |
| E_PAW | 1.9e-7 Ha |
| forces | 1.0e-8 Ha/Bohr (largest force 0.024) |
| stress | 3.7e-9 Ha/Bohr^3 |

The force also agrees with a central difference of the energy (h = 0.01 Bohr) to 3e-5 Ha/Bohr. The
symmetry-reduced 3x3x3 mesh equals the full mesh, and a restart after a move equals a new system.

D1 against central differences of E_PAW:
- LDA agrees to the differences' own error.
- PBE agrees to 5e-6 at the free atoms' becsum, and to 0.5% for strongly anisotropic ones. QE's potential
  takes the divergence of the gradient term after projecting it onto the harmonics up to lmax_rho + 2, so it
  is not the exact derivative of its energy. Both codes do the same, so the forces are those of QE's D.

QE's printed parts ("PAW hartree energy AE" and so on) are in Ha despite the Ry label, and the PS parts
carry the opposite sign. They also come from a different becsum than the one-centre energy: they sum to
1.6e-7 Ha off it. Each part differs by 5e-5 Ha between the codes while AE - PS agrees to 4e-7 Ha, so the
test compares the differences.

The overlap of this data set is indefinite in the plane-wave basis. At k = (0.1, 0.2, 0.3) it has one
eigenvalue per atom near -4e-3 (-3.7e-3 and -3.5e-3 at 15 Ha, -4.4e-3 at 25 Ha); the others lie between 0.50
and 1.16. QE 7.6's Davidson stops on it ("S matrix not positive definite" in cdiaghg), but its CG runs, and
the reference uses CG.

LOBPCG works with this overlap, but the residual does not fall monotonically: now and then it doubles on the
way down.
- The old rule ended a solve once the residual rose by half after the second iteration. Here it cut every
  solve after three iterations: 45 SCF steps.
- With an overlap, a solve now ends when the residual exceeds ten times its smallest value: 26 steps (25 on
  the gate's mesh, 7808 H applications); 20 with the diagonal preconditioner (below).
- Without any rule, a fixed-potential solve reaches 1.5e-10 and then collapses (0.5 within 30 iterations).
  The ten-times rule stops it at 2.3e-9.

Tried with no effect:
- refreshing S X and re-S-orthonormalising X in every iteration;
- projecting P out of X twice;
- mixer history, metric and the eigensolver's iteration cap.
A two-step orthonormalisation of the blocks (plain, then the S-Gram eigenbasis without its small S-quotients)
was slower at every threshold.

After a random move of 0.07 Bohr the warm start takes more SCF steps than a cold one but fewer H
applications, because its eigensolves stop early while the density error is small:

| Case | Warm: steps, H applications | Cold: steps, H applications |
|---|---|---|
| Si2 PAW | 29, 6976 | 26, 8128 |
| Si2 norm-conserving, same cell | 16, 2304 | 14, 2432 |

Spin-polarised PAW (29 Nov 2026, later). Ferromagnetic Fe2 in a sheared cubic cell (JTH 1.1 Fe: 3s 3p 3d
4s, 18 projectors, l_max_rho 4), 2x2x2 k-points, Gaussian smearing 0.05 Ha, against QE 7.6:

| Functional | Energy | Forces | Stress |
|---|---|---|---|
| LDA (PW), a = 5.6 Bohr, 3.76 mu_B | 1.5e-8 Ha | 2.0e-8 Ha/Bohr | 6.3e-9 Ha/Bohr^3 |
| PBE, a = 5.3 Bohr, 2.59 mu_B, before | 8.3e-6 Ha | 3.3e-8 | 2.2e-8 |
| PBE, after | 1.6e-8 Ha | 3.4e-8 | 2.2e-8 |

The PBE difference was not PAW's. QE's spin-polarised PBE correlation (XClib pbec_spin) rounds gamma to
0.031091, while its unpolarised pbec has the exact (1 - ln 2) / pi^2. Norm-conserving bcc Fe with PBE in
both codes was 7.4e-7 Ha per atom off for the same reason, and no gate had a spin-polarised GGA before
(the iron gates were LDA). pbe_qe's two-spin kernel now takes the rounded gamma
(tools/xcgen/gen_xc.py, loupdft/pyref/xc.py); its unpolarised kernel keeps the exact one, as QE does. So
at nspin = 2 a system without a moment differs from its nspin = 1 calculation by that rounding (1e-5 of
the correlation gradient correction), in both codes. The NC iron case is now a gate in
tests/test_g5_scf_qe.py (8.3e-9 Ha); the PAW one is in tests/test_paw.py.

QE prints the total magnetisation with two decimals (F9.2): differences of 2e-3 mu_B are its rounding.
The one-centre spin XC now follows QE's conventions where they differ from the plane-wave part's:
- the LDA of |n| and zeta = m / |n| kept within [-1, 1];
- exchange gradient corrections per spin, none below 1e-10;
- the correlation gradient correction with zeta kept within 1 - 1e-6, none at n <= 1e-6 or |grad n| <= 1e-6.
They change nothing measurable in these cases (no negative spin density occurs), but they are QE's.

Search directions with an overlap (29 Nov 2026, later). The Hamiltonian-diagonal preconditioner had been
left off with an overlap, which left the kinetic one. Steps and H applications to 1e-11 Ha:

| Case | Kinetic (old) | Diagonal: kinetic and mean field | Diagonal plus D and q of the projectors |
|---|---|---|---|
| Si2 PAW, 2x2x2 | 26, 8128 | 20, 6208 | 21, 6400 |
| Si8 PAW (random 0.01 shifts), 2x2x2 | 31, 24800 | 22, 17440 | 21, 16640 |
| Fe2 PAW spin (metal, forced on) | 25, 34560 | 26, 35328 | 25, 34176 |
| Au ultrasoft (metal, forced on) | 20, 3840 | 22, 4400 | 20, 4240 |

The third column is QE's h_diag - eps s_diag, with D^spin_ij and q_ij weighted by Re(beta_i conj beta_j)
per plane wave. It moved the steps by one either way and needs a kernel over every atom's projector pairs
each solve, so it was not kept. The diagonal is now used with an overlap as without one. The metals keep
the kinetic preconditioner by the existing rule. QE's Si2 PAW takes 13 steps (CG, its own stopping rule).

Speed of a larger PAW cell (29 Nov 2026, night). Si64 at Gamma, PBE, 15/60 Ha, 153 bands, displaced by
0.02 Bohr, JTH 1.1. One RTX 4000 Ada (murphy, 36 host threads), cold SCF to the defaults (14 steps):

| Build | SCF | Forces and stress | Main costs |
|---|---|---|---|
| `702560a` (double-precision tail with S) | 26.8 s | 1.34 s | the double LOBPCG: orthonormalisation 7.2 s, Rayleigh-Ritz 5.2 s, products with the inverse 3.3 s |
| `756107d` mixed tail with S | 10.55 s | 1.34 s | PAW one-centre (host, untimed then), dense eigensolver 1.2 s, screened D 1.07 s, augmentation stress 0.95 s |
| `f02f094` screened D and augmentation stress as matrix products | 9.77 s | 0.37 s | one-centre 4.3 s (27 calls), screened D 0.33 s, augmentation stress 0.031 s |
| `b955629` one-centre XC in radial blocks | 9.29 s | 0.35 s | one-centre 3.8 s |
| `8a5b555` one-centre XC on the device | 8.65 s | 0.33 s | one-centre 3.19 s (28 calls): the device's points 2.84 s |
| `99e8d83` one one-centre evaluation per step | 7.19 s | 0.33 s | (measured on `f4ba624` with `real_gamma=0`) |
| `f4ba624` real wavefunctions at Gamma | 4.93 s | 0.28 s | one-centre 1.94 s (16 calls): the device's points 1.64 s; dense eigensolver 0.39 s, screened D 0.38 s |
| `a2406cf` one-centre core tails skipped, points shared with the host | 4.39 s | 0.24 s | one-centre 1.2-1.3 s (17 calls): device 62 ms and host 40 ms a call at once; dense eigensolver 0.39 s, screened D 0.38 s |
| augmentation on the half sphere, screened D a real product | 4.07 s | 0.21 s | screened D 0.088 s, augmentation density 0.056 s, becsum 0.106 s |

Norm-conserving Si64 in the same cell (ONCV, real wavefunctions): 0.96 s.
- The mixed tail (`756107d`) is the norm-conserving one with S. It holds S X beside H X in double
  precision, and S W, S P, S T in single. The Gram matrix of the new block is Y^H S Y, and the search
  blocks are S-orthonormalised as tall blocks. H X and S X are recomputed in full at every solve, since
  the D_ij change with the potential.
- Against the double tail it takes at most one step more (Si2 21 against 20, Si8 23 against 22). The
  energies agree to 1e-12 Ha. New tests compare it with double precision on Si2 PAW and an Au pair:
  1e-9 Ha, 1e-7 Ha/Bohr, 1e-9 Ha/Bohr^3.
- The screened D was one reduction per (atom, pair) with a sincos per G: 77 ms a step. It is now a
  product of the Q tables with W[G][atom] = conj(V) exp(-i G.R) per species: 24 ms.
- The augmentation stress evaluated the strained Y_LM and radial tables per atom and G. Summing the atoms
  first (U = W B, one product per block of G) makes it 31 times faster.
- The one-centre XC part is bound by the functional, not by memory. Working through the radial mesh in
  blocks of 64 points (identical to the last bit) gained 0.4 s. The rest is about 150 ns per point and
  core: 13.5 M points (64 atoms, 2 parts, 45 directions, 2342 radial points) per call, 27 calls per SCF.
- The one-centre exchange and correlation on the device (`8a5b555`, PawXcDevice): one thread per part,
  direction and radial point with the host's discretisation, the per-point physics shared with the host
  (`paw_xc_point.hpp`), the potential's harmonics as sums over the directions. The host's two projections
  of the divergence (onto the harmonics up to lmax_rho + 2, the angular divergence in the directions, back
  onto the density's harmonics) are one matrix over the directions per component, formed once. Densities,
  Hartree terms and the D integrals stay on the host. Device against host: 4e-14 Ha in the energy, D1 to
  8e-15 relative (Si, Fe; LDA, PBE; one and two spins); the host path (`paw_device=0`) kept its bits.
- On the RTX 4000 Ada this gained only 15%: of the 3.19 s, the device's points took 2.84 s, 100 ms per
  call. The kernel is bound by double-precision arithmetic, which Ada runs at 1/64 of single (offline
  census for sm_89: some 520 double-precision instructions for the PBE functional, 140 for the kernel's
  own densities and gradients, of which nine divisions per point and spin, now tables: `6b135fd`). 36 host
  threads were about as fast. On an A100 (double precision at half of single) the same kernel should take
  a few ms per call; not measured yet. The other parts together: 0.47 s (set-up 0.17, densities and
  Hartree 0.13, D integrals 0.05, transfers 0.07, harmonics 0.05).
- One evaluation per step (`99e8d83`): the SCF evaluated the one-centre terms at the input becsum (for D1)
  and again at the output becsum (for E_PAW of the step's energy, a functional of the output density). The
  second is now E_PAW(B_in) + D1(B_in) (B_out - B_in) from the first, as QE's iterations take epaw and
  deband at the input; the last step's E_PAW(B_out) is evaluated exactly, so the converged energy is
  unchanged. Si2 on 2x2x2: the same steps and H applications, final energies equal to 1e-12, step energies
  apart at second order in B_out - B_in. `paw_step_energy=1` evaluates every step.
- Real wavefunctions at Gamma for ultrasoft and PAW data sets (`f4ba624`): the Hamiltonian's non-local
  and overlap products, the solvers, forces and stress already worked from the wavefunctions' own basis;
  becsum now projects in the basis of its projectors (real products on the half sphere), and the
  augmentation charges, the overlap and the per-spin screened D are built on the half sphere's
  projectors. Real against complex: 1e-13 Ha, 1.5e-9 Ha/Bohr, 2e-10 Ha/Bohr^3 (PAW Si8, spin-polarised
  PAW Fe2, ultrasoft Au2 in mixed and double precision).
- Si64 on murphy (medians of three cold starts; tree `f4ba624`): real wavefunctions with the one-centre XC
  on the device 4.93 s (16 steps), on the host 5.35 s, complex wavefunctions on the device 7.19 s (14 steps;
  the step energy of `99e8d83` saved 1.46 s of the 8.65 s). Energies equal to 1e-11 Ha, forces to 3e-8
  Ha/Bohr, stress to 4e-12 Ha/Bohr^3. Forces and stress 0.28 s. The norm-conserving cell: 0.76 s. Of the
  4.93 s the one-centre terms take 1.94 s, 1.64 s of it the device's points.
- The core tails (29 Nov 2026, afternoon). QE zeroes the pair functions phi_i phi_j beyond iraug and the
  augmentation functions end there, so from one point past iraug on (the radial stencil) both parts see
  their spherical cores alone: the exchange-correlation energy of those points is a constant of the
  species and part, computed once at set-up (`SpeciesData::xc_end`, `tail_ae`, `tail_ps`). D1 integrates
  below kkbeta = iraug, so the potential is formed on [0, kkbeta) only. JTH Si and Fe: 1933 and 1953 of 2342
  radial points evaluated (17% fewer). Energies as before to 5e-13 Ha, forces to 1e-15 Ha/Bohr (Si64).
- Points shared between host and device (`paw_device_share`). The device evaluates the first members of
  every group (species and part) on a thread of its own; meanwhile the host's threads, one core left to
  the device's thread, take the rest. A fixed share puts that fraction of every group on the device. The
  automatic one is all on the device where double precision is fast (fp64_ratio <= 4: A100, H100), else a
  cost model: a part costs points times directions, a host thread takes 50 times the device's time for it
  (measured on murphy), and the host takes whole rounds of parts while that shortens the call. Si64 on 35
  threads: 35 of the 128 parts on the host; two-atom test cells: none (with a fixed 0.55, one atom of two
  on one host thread, tests/test_paw.py took 49 s on murphy against 18 s on leto unsplit). The split
  depends on the data, the share and the thread count only, so results repeat; host and device agree to
  1e-12 (gated: shares 1 and 0.5 against the host).
- Si64 on murphy, medians of three: 4.93 s (`d08354c`), 4.74 s with the tails skipped, 4.34-4.40 s with
  the split as well (automatic, or 35, 58 or 70 parts on the host: within 1%), 5.43 s all on the host.
  Energies to 3e-12 Ha of `d08354c`, forces to 2e-9 Ha/Bohr. Forces and stress 0.28 -> 0.24 s.
- The augmentation on the half sphere (29 Nov 2026, afternoon). Q_ij(r) and the potentials are real, so
  every sum over G of the augmentation (screened D, forces, stress) pairs G with -G into twice the real
  part, and the augmentation density at -G is the conjugate of that at G. The Q tables hold half of the
  sphere (half the memory), the sums run over it with weight 2 (1 at G = 0), and the screened D is a real
  product of the tables (2 nhalf reals per pair) with w conj(W): a quarter of the complex product's
  arithmetic, its contraction split into slices of 8192 reals (a batched product summed in a fixed order;
  the output, 36 pairs by 64 atoms, gave cuBLAS too few tiles). Si64 PAW at Gamma on murphy: SCF 4.38 ->
  4.07 s, screened D 379 -> 88 ms (16 calls), density 108 -> 56 ms, stress 31 -> 16 ms, forces 10 -> 6 ms;
  energy to 1e-12 Ha, forces to 1e-9 Ha/Bohr. Suite: 445 passed (the QE gates of ultrasoft and PAW
  unchanged).
- The one-centre exchange and correlation in single precision for the single-precision SCF steps
  (29 Nov 2026, evening; `paw_single`: 0 never, 1 where double precision is slow (fp64_ratio > 4, the
  default), 2 always). The functionals (`xc_generated.hpp`, generated with `R` literals), the per-point
  physics (`paw_xc_point.hpp`) and PawXcDevice's kernels are templates of the real type; the tables are
  uploaded in both precisions, densities and the energy sums stay double. The single-precision kernel has
  one double-precision instruction left (cuobjdump of the sm_89 build: 1 against 15367). In that mode all
  parts go to the device (no host share). The double-precision steps and the final energy are unchanged;
  a repeated step that leaves single precision evaluates D1 again in double. Single against double (two
  atoms, random becsum): E_xc 1.3-2.1e-7 relative, D1 at most 1.1e-7 of its largest element (Si and Fe,
  LDA and PBE, one and two spins), below the noise of the single-precision wavefunctions. Gated: 2e-6 and
  2e-5 of those; a whole calculation with `paw_single` 0 and 2 agrees to 1e-9 Ha, 1e-7 Ha/Bohr.
- Si64 PAW at Gamma on murphy: a single-precision call takes 24 ms against 88 ms (7 of 16 steps), SCF
  4.05 -> 3.70 s at the same 16 steps (profile: one-centre 1.31 s -> 0.79 + 0.17 s). Over five seeds the
  step counts split into two groups in both modes, 15-16 and 22-23 steps (paw_single 0: 15, 15, 15, 16,
  22; 1: 15, 16, 18, 23, 23), which hides the gain in the medians (3.88 and 3.90 s). The long runs leave
  single precision by the stall rule after 7-8 mixed single-precision steps; after the switch their
  density error falls by a quarter a step for eight steps (the eigensolver at 0-1 iterations: the bands
  are converged, the mixing stalls), against a factor 3 a step in the short runs, which leave by a
  repeated step (that step is not mixed). See the mixer's history at the switch below.
- The mixer's history at the switch to double precision (`fp32_mix_reset`; the default 3 since 29 Nov
  2026, evening, see the end of this item). Emptying it
  (with the last input, so the next step is a plain one) at every switch: Si64 PAW over 8 seeds 15-22 ->
  15-17 steps (median 3.59 -> 3.53 s), but norm-conserving cells lose half a step to a step over 6 seeds
  (si64 10.2 -> 11.2, lif64 11.0 -> 11.7, o2 11.2 -> 12.3; li54, si2 8x8x8, Si64 r2SCAN equal): there the
  single-precision steps' differences are worth keeping. Only when single precision is left because it
  stalled (1): every norm-conserving case identical (si64, lif64, li54, o2, si2, fe, si8 3x3x3, r2SCAN),
  Si64 PAW one of four long runs fixed (10 seeds: 23 -> 16), the others leave by a repeated step. At every
  switch on augmented cells (2): Si64 PAW mean 3.89 -> 3.50 s, Si8 PAW 3x3x3 1.71 -> 1.65 s, Au32
  ultrasoft 2x2x2 equal steps, Fe16 PAW spin-polarised 2x2x2 31 -> 32 steps on every seed (+3.6%).
  Emptied when single precision is left by a stall or a repeated step, the exits where the density error
  is the eigenvectors' noise (3): norm-conserving cells as before (8 cases, 6 seeds: medians equal, one
  si64 and one fe seed a step more), Si64 PAW 15-23 -> 15-17 steps (10 seeds on leeloo: mean 3.75 ->
  3.37 s, median 3.46 -> 3.36 s; 8 on murphy: 3.80 -> 3.49 s), Si8 PAW unchanged (it leaves cleanly),
  Au32 equal steps, Fe16 again a step more. Metals keep the history: the plain step that follows an empty
  one takes their small mixing factor, and their history holds the long-wavelength response. The default
  is therefore 3 with fixed occupations only.
- The one-centre buffers kept from call to call (PawOneCentre::groups_): the radial densities and
  potentials of all parts (some 120 MB for 64 Si atoms) were allocated and zeroed on one thread at every
  call ("set-up", 9 ms), and the Hartree potentials allocated in the threads; now each part's density is
  zeroed in its own task and the vectors keep their pages. Si64 PAW on leeloo, two alternations: SCF
  3.54-3.57 -> 3.35-3.38 s at the same 15 steps; the single-precision calls 77 instead of 144-170 ms, the
  D1 integrals 24 instead of 63-67 ms.
- Finer host tasks (29 Nov 2026, evening): a host part is two tasks, the halves of its radial range split
  on a block boundary (`xc_range`: the potential's harmonics, h's projections and the angular divergence
  of a block depend on that block alone, so the halves give the whole range's potential bit for bit; the
  energy's sums by direction come in two halves; the divergence's radial derivative follows per part on
  the whole mesh, `xc_divergence`). The cost model counts rounds of half parts and tries every count of
  host parts: Si64 on 35 threads puts about 52 of 128 there instead of 35. Leeloo, two alternations
  against `d695be1`: a double-precision one-centre call 74 -> 61 ms (8 calls 594 -> 486-496 ms), profiled
  SCF 3.27 -> 3.16-3.17 s at the same 15 steps, forces and stress 0.191 -> 0.177 s.
- Next: the remaining double-precision H X and S X of every solve (they share B^H X: the projection after
  orthonormalize_near is (B^H X) R^-1, about 1.3% of Si64 PAW); the functional in pairs of singles for the
  double-precision steps on cards with slow double precision (the device's points are 0.5 s of 3.2 s).

### DFT+U with ultrasoft and PAW data sets (29 Nov 2026)

Quantum ESPRESSO's "atomic" Hubbard projectors with an overlap operator are S phi (orthoUwfc: copy_U_wfc of
s_psi applied to the atomic wavefunctions; checked in the 7.6 source). Built that way:
- `NonlocalProjectors::dress_with_overlap`: the Hubbard set's table becomes S phi = phi + B q B^H phi in
  both precisions, after every update of the positions; phi and B^H phi are kept for the derivatives. The
  Hamiltonian, the occupations and the mixed-precision solver use the table as before.
- Forces and stress (`hubbard_overlap_adjoints`): at fixed wavefunctions dp = <d phi|S psi> + <phi|dS|psi>,
  so with c = V_U p the derivative is 2 Re sum [d phi conj(y_phi) + d B conj(y_beta)] with
  y_phi = sum w f (S psi) conj(c)^T and y_beta = sum w f psi conj(q B^H phi c)^T + phi M^H,
  M = q sum w f (B^H psi) conj(c)^T. The atoms' and the strain's derivatives of phi and B are the existing
  contractions of each table with its adjoint; S-orthonormality is the pseudopotential set's eps q term,
  with the eigenvalues of the Hamiltonian that includes V_U.
- PAW: the Hubbard occupations and the becsum are mixed as one auxiliary vector, the occupations measured
  (QE's ns_ddot) and the becsum not (`aux_measured`).
- The reader scales atomic wavefunctions to norm 1 as QE does (upf_check_atwfc_norm: occupation >= 0, norm
  with the file's q for ultrasoft and PAW data, off by more than 1e-6). Of the test tables this changes the
  JTH Fe 4s 3p 4p 3d 4d (the 3d by 1e-5) and the 2s of the two Li tables cut at 8 and 10 Bohr; QE's output
  names the same ones. Without it, E_U of the PAW Fe2 cell was 2.0e-6 Ha below QE's at equal forces.
- JTH 1.1 names none of its atomic wavefunctions, and QE chooses Hubbard shells by name: the test labels
  the Fe table (3s 4s 3p 4p 3d 4d, `tests/util.py`).

| Case | Energy | E_U | Forces | Stress |
|---|---|---|---|---|
| Au pair, ultrasoft, LDA, U = 0.15 Ha on 5d, 1x2x2 k-points | 4e-8 Ha | QE's digits | 3e-8 Ha/Bohr | 1.3e-8 Ha/Bohr^3 |
| Fe2, PAW, PBE, two spins, U = 0.1 Ha on 3d, 2x2x2 k-points | 1.6e-8 Ha | 5e-9 Ha | 1.6e-8 Ha/Bohr | 5e-8 Ha/Bohr^3 |

The Au force against the central difference of the energy: 1.3e-5 Ha/Bohr at h = 0.01 Bohr (the plain
ultrasoft force: the same bound). Real wavefunctions at Gamma in mixed precision against complex ones in
double, and the symmetry-reduced mesh against the full one, are gated as well.

Not built or not gated:
- (Built 30 Nov 2026: meta-GGAs with ultrasoft and PAW data sets; section 10, "r2SCAN with ultrasoft and
  PAW data sets".)

### r2SCAN with ultrasoft and PAW data sets (30 Nov 2026)

- **Ultrasoft:** tau comes from the smooth wavefunctions alone (QE's convention); the augmentation charges
  enter rho and its gradient. The derivative path passes tau to the forces and stress. Gated by finite
  differences on the Au pair (tests/test_mgga_core_overlap.py): forces within 1e-6 Ha/Bohr, stress 2e-6.
- **PAW:** the one-centre terms carry tau: tau_LM = 1/2 sum_ij B_ij c(LM; ij) (r^2 R_i' R_j' + kappa R_i R_j),
  kappa = (l_i(l_i+1) + l_j(l_j+1) - L(L+1)) / 2, and D1 gains 1/2 c int (...) v_tau,LM. The all-electron
  core's tau from PP_GIPAW_CORE_ORBITALS, the pseudo core's vW form. On the host only (no device path for
  meta-GGAs). Gated (tests/test_paw_mgga.py): D1 against the one-centre energy's differences (1e-4
  relative), forces and stress against the free energy's differences on Si2 and spin-polarised Fe2, and the
  Si lattice constant against PseudoDojo's norm-conserving r2SCAN within 1%. No code at hand runs r2SCAN
  with these data sets, so there is no external oracle.

### Orthogonalised atomic Hubbard projectors (29 Nov 2026)

Quantum ESPRESSO's "ortho-atomic" projectors (orthoUwfc_k and ortho_swfc in the 7.6 source): with Phi the
atomic wavefunctions of every atom (each of the files' wavefunctions with an occupation >= 0, QE's
natomwfc), O = Phi^H S Phi, the projectors are the Hubbard shells' columns of S Phi O^{-1/2}. Built as
`OrthoAtomic` (`hubbard_projectors="ortho-atomic"`):
- Phi is a projector set over all atomic wavefunctions; per k-point O, its eigenpairs (batched solver), X =
  O^{-1/2} and the table T = S Phi X E (E: the Hubbard columns) are made once per geometry, and T replaces
  the Hubbard set's table. The Hamiltonian, the occupations, the mixed-precision solver and the
  symmetrisation use it as they stand (Loewdin orthogonalisation commutes with the crystal's operations).
- Forces and stress in reverse mode instead of QE's derivative of O atom by atom: with y the Hubbard
  table's adjoint (dE = 2 Re sum conj(y) dT), O = U diag(lam) U^H and the divided differences
  F_ij = -1/(sqrt(lam_i) sqrt(lam_j) (sqrt(lam_i) + sqrt(lam_j))) of lam^{-1/2},
  W = (S Phi)^H y E^T, Z = U [F o (U^H W U)] U^H, L = y E^T X + Phi Z,
  y_Phi = S L + S Phi Z^H and y_B = L (q B^H Phi)^H + Phi (q B^H L)^H
  are the adjoints of the two projector sets Phi and B, whose existing contractions give the forces and the
  stress: a few products of M columns per k-point, whatever the number of atoms.

Against Quantum ESPRESSO 7.6 (HUBBARD {ortho-atomic}, the same files, k-points and FFT grids; the forces
with the mean removed):

| Case | Energy | E_U | Forces | Stress |
|---|---|---|---|---|
| bcc Fe, NC, LDA, two spins, U = 0.15 Ha on 3d (3d 4s 4p orthogonalised) | 3.6e-8 Ha | 1.1e-9 Ha | (zero) | 3.5e-9 Ha/Bohr^3 |
| sheared Fe2, NC, LDA, two spins, U = 0.15 Ha on 3d | 1.2e-8 Ha | 2.0e-8 Ha | 4.5e-9 Ha/Bohr | 3.8e-9 Ha/Bohr^3 |
| displaced LiF, NC, PBE, U = 0.2 Ha on F 2p | 1.3e-8 Ha | 2.7e-9 Ha | 2.1e-8 Ha/Bohr | 1.8e-9 Ha/Bohr^3 |
| Au pair, ultrasoft, LDA, U = 0.15 Ha on 5d | 3.9e-8 Ha | 7e-10 Ha | 8.1e-8 Ha/Bohr | 9.9e-9 Ha/Bohr^3 |
| Fe2, PAW (JTH), PBE, two spins, U = 0.1 Ha on 3d | 6.3e-9 Ha | 5.2e-9 Ha | 1.0e-8 Ha/Bohr | 4.8e-8 Ha/Bohr^3 |

The orthogonalisation moves E_U by 6e-4 Ha (bcc Fe) to 2.8e-2 Ha (Au) from the atomic projectors'. The
occupations and V_U against dense NumPy matrices (Loewdin over all atomic wavefunctions; 1e-10), LiF's
forces and stress against central differences of the energy, real wavefunctions at Gamma against complex
ones, and LiF with its 111 axis on the reduced k-mesh against the full one pass as for the atomic
projectors (tests/test_hubbard.py, test_ultrasoft.py, test_paw.py; full suite on leto: 456 passed).

### Speed candidates not done (state of the late night of 28 Nov 2026)

Done since the list of the night before: the narrower search block, the Ewald pair sums, zero-weight
bands, Hubbard shells with real wavefunctions, molecules in the timing set. Open, with the measurements
that exist:
- (Done 1 Dec 2026: the search directions on metals, a rule by d- and f-block species; section 9.)
- (Done 1 Dec 2026: the functional evaluated once per symmetry orbit of grid points, `xc_orbits`.)
- Field transforms on the grid of the primitive translations (eighth review: a 64^3 field of an fcc
  crystal in its cubic cell on 64 x 32 x 32 points, 2.5 to 3.1 times on the transform chain; not yet in an
  SCF).
- (Done 1 Dec 2026: projector columns updated only for the atoms that moved.) (The Ewald phases factored
  by Miller axis are in.)
- Occupation searches that skip saturated smearing tails (seventh review: 27 -> 9 ms for 51200 states on a
  CPU), a spin sector seeded for molecules (seventh review, needs a known moment).
- Folding (`loupdft/folding.py`; `fold=True` in the ASE calculator, off by default because the electronic
  state must repeat as the atoms do): a cell whose motif lattice is oblique gets the motif's own grid
  without a statement of the equivalent supercell grid, and the engine itself does not look for repeats.
- (Done 29 Nov 2026, evening: the density of real wavefunctions with the fused inverse transform, about
  neutral on the Ada card, section 9; to be measured on an A100.)
- Starting guesses (fifth review), body-centred sampling of the wavefunction grid (fifth review), tau
  mixing (fourth review; the Si216 review's joint density and tau mixing saved 4% of the H applications
  and no step). (Measured 29 Nov 2026, night: wavefunction extrapolation for warm starts, section 9, off by
  default.)
- (29 Nov 2026) A band count that ends on a complete degenerate level (section 9, Si8); hard locking of
  converged bands in the tails (a draft was reverted); the A100's TF32 or 3xTF32 products for the
  single-precision phase; the Si216 review's y-z planes of a 108 grid in shared memory (its mode 3, 1 s of
  53 s on an A4000).
- (Done 29 Nov 2026, night: the dielectric model for insulators with vacuum, section 9; H-Si(111) slabs of
  8 to 16 bilayers 13 to 15 steps instead of 26 to 43 or none.)
- For ten times more on disordered cells the ninth review's budget is the measure: 0.17 s (Si64) and
  0.07 s (LiF64) would be left for the whole electronic solution, and a restart at identical positions
  already takes 0.44 and 0.83 s. Its proposals: a localised representation of the occupied space for
  large gapped systems (measured 1 Dec 2026, section 9: cut SCDM orbitals need 60 to 90% of a 64-atom LiF
  cell per orbital for density errors of 1e-4 to 1e-5, and more in Si; not built), and for trajectories
  one occupied-state check that shares its work with forces and stress.

### Precision programme (second review): done 1 Dec 2026

The scorecard, the final residual at the output density, the qualified core-tau convention and r2SCAN
molecules below a density error of 1e-9: section 9, "The plan's open items (1 Dec 2026)".

## 11. The build against the blueprint (state of 30 Nov 2026)

Each item of `Architecture.md.txt`, in its order, is marked as one of four states:
- built;
- built another way (the reason is in section 5);
- partly built;
- not built (with what stands in the way).

Sections 4, 9 and 10 hold the evidence.

### Track 1: pseudopotentials and the oracles

| Blueprint item | State |
| --- | --- |
| Norm-conserving UPF v2 first, gated against QE | built; G5/G6 against QE 7.5 and 7.6 (15 SCF cases, forces, stress) |
| PAW (JTH, generalised H psi = eps S psi, augmentation on a dense grid, one-centre D_ij, Torrent forces and stress) | built from UPF files; gated against QE 7.6 (Si2, spin-polarised Fe2, with DFT+U) |
| PAW-XML (GPAW format) reader | not built: the JTH table is read as UPF (the same data sets); the XML files are in `~/loupdft_tables`. An XML reader would have to map GPAW's conventions (the zero potential vbar, the compensation charges' shape functions) onto the UPF quantities the engine uses, and no GPAW is installed to check it against |
| GPAW as the PAW oracle, DFTK.jl as the CI oracle | built another way: QE 7.6 for PAW, NumPy references for the operators (DFTK.jl and Julia not approved; GPAW not installed) |
| Ultrasoft data sets | built (not in the blueprint), gated against QE |
| r2SCAN with ultrasoft and PAW data sets, and the core's tau | built 30 Nov 2026 (section 5, and section 10: "r2SCAN with ultrasoft and PAW data sets"): gated by finite differences and against norm-conserving r2SCAN (no external code runs these combinations); the PAW one-centre meta-GGA terms run on the host only |

### Track 2: the VRAM-resident engine

| Blueprint item | State |
| --- | --- |
| Static VRAM arena, no allocation per step | built (`src/core/arena.*`; a checked mode for compute-sanitizer since 29 Nov) |
| Unified padded [N_kspin, N_band_pad, N_pw_pad] layout | built (the L2 plane-wave layout) |
| Multi-structure batching | built: frames of one cell packed as channels of one Hamiltonian (`System.label_packed`, 1 Dec 2026: one projector product, one batch of transforms, one LOBPCG solve and one density pass for all frames; norm-conserving, one spin, no symmetry; section 9, "The plan's open items"), and several different systems at once from host threads (`loupdft.concurrent`) |
| (not in the blueprint) k-points beyond the card's memory | built as windows of k-points with the wavefunctions in host memory (`k_window`, section 9): energies only, norm-conserving. A deviation from "100% VRAM-resident", approved by the owner on 30 Nov for the ACWF meshes |
| CUDA Graphs | built as an option (`cuda_graphs`, off by default): the H product is captured and replayed. It gains 0 to 2.6% on label-sized cells (section 9, 1 Dec 2026): the host's reads between the solver's steps (eigenvalues, small factorisations) are where these cells wait, and they stay |
| Pruned FFTs with the V_loc psi product fused | built with cuFFT and generated register kernels for the x transforms (cuFFTDx not approved) |
| Fused PBE and r2SCAN XC kernels in FP64 | built (generated), gated against Libxc 7 |
| Reciprocal / real-space projector dispatch | partly: real-space projectors built as an option for real wavefunctions at Gamma with norm-conserving sets (`rs_projectors`, King-Smith masked; 1 Dec 2026, section 9), but ten times slower than the reciprocal GEMMs on Si64 and Si216, so no dispatch chooses them; reciprocal projectors elsewhere and for forces and stress |

### Track 3: precision

| Blueprint item | State |
| --- | --- |
| Emulated FP64 products (Ozaki-II) | built as cuBLAS's fixed-point emulation, chosen per product from a measured crossover (`gemm_emulation = 3`) |
| G-shell blocking of the emulated products | not built |
| BF16x9 on datacenter Blackwell only | not built (no such card available) |
| Precision schedule: FP32 early, FP64 polish; density, XC and mixing in FP64 | built: single-precision LOBPCG, a mixed tail (FP64 X, FP32 search blocks), FP64 fields; single-precision XL-BOMD budget steps |
| Promotion state machine | built as the SCF's precision switch, with steps repeated on eigenvector noise (`eig_noise_ratio`) |

### Track 4: solvers

| Blueprint item | State |
| --- | --- |
| Block Davidson | built (an option); LOBPCG is the default (section 5) |
| CheFSI with Lanczos bounds and adaptive degree for N_b > 1000; S^-1 by Woodbury under PAW | built (section 9, 30 Nov): Lanczos upper bounds, an adaptive degree, S^-1 by Woodbury for ultrasoft and PAW data sets, real vectors at Gamma, the filter in single precision. At 1000 bands it is 2.7 times faster than double-precision LOBPCG and fits where LOBPCG does not; the mixed LOBPCG is still 1.2 times faster there. Limit: a data set whose S is indefinite on the basis (JTH Si) is refused, with a message; its Rayleigh-Ritz step is double precision throughout |
| Grassmann (direct minimisation) fallback | built (`direct_min`, section 9): preconditioned CG on the occupied subspace with a secant line search on the gradient, as a fallback or after a few SCF steps; norm-conserving with fixed occupations (two spins with `fixed_moment`), with or without U (it converges the LiFePO4 cell the SCF does not, in 1059 iterations). Since 1 Dec 2026 also the ensemble form (Freysoldt, Boeck, Neugebauer) for smearing and for ultrasoft and PAW data sets (section 9, "Ensemble direct minimisation"); r2SCAN on PAW converges since alpha is regularised below 0; spin-polarised PAW Fe2 converges since eta's part is conjugated too (171 iterations; 1 Dec 2026). It is no faster than the SCF on the cells tried |
| MRCQR and the four-tier orthogonalisation ladder | built in three tiers (section 5): Cholesky QR twice, MRCQR with a trigonometric sketch in FP64 and its QR on the host, a shifted Cholesky QR; no Householder tier. Gated in tests/test_g0_ladder.py |
| ML-initialised density (ELECTRAFI, AugNet) | not built: needs trained models (blueprint: optional, Phase 4) |
| Subspace extrapolation for MD and relaxations | built (`restart_waves`, Loewdin-aligned; off by default, as measured) |
| Dissipative XL-BOMD, 3 to 5 steps a frame | built (`restart_xl`, step budgets of 3; NVE drift within 1 meV/atom/ps on Si64, Li54, and SiO2 at 1160 K) |
| LDOS + dielectric preconditioned mixing | built (a GMRES solve; LDOS for metals with long cells, Resta's model for insulators with vacuum) |
| Metric-weighted Anderson (q1), Tikhonov, restart on an ill-conditioned history | built (history 8) |
| Charge and magnetisation mixed apart | built (`alpha_mag`) |
| Automatic damping on oscillating slabs | built another way: the LDOS preconditioner takes the slabs (Al(001), 9 layers: 13 steps against 34 without it). A detector that halved the steps when the energy change alternated in sign was built and measured; it cost steps (section 9) and was dropped |
| tau and PAW rho_ij mixed with the density's coefficients | built: the Hubbard occupations and the PAW becsum are auxiliary vectors; since 30 Nov tau rides along on the device (`mix_tau`), which made AFM-II FeO with r2SCAN converge (section 9) |

### Track 5: roofline

Track 5 is not a build item. Section 9 records measurements in place of the model:
- the RTX 4000 Ada and the A100 on Colab;
- the comparisons against QE 7.6 on the same cards.

The blueprint's four PAW regimes have not been run at full size (1 Dec 2026, section 9): their arenas
(by the high water of reduced runs, 32 to 60 GB) need an 80 GB card. Reduced versions ran on a 20 GB card:
R1 and R2 converge (16 and 31 steps); the 95-atom R3A and R3B converge in 49 and 53 steps with
`mix_alpha` 0.15 and history 12, and R3A at 191 atoms in 54; the full 383-atom R3A stalled in its first
step under CheFSI in a 19.5 GB arena (section 9).

### Track 6: build or reuse

- **Built as planned:** a clean-sheet C++20/CUDA engine with one-way layers (`tools/check_layers.py`).
- **Off the shelf, as planned:** cuBLAS, cuSOLVER, cuFFT, and simple-dftd3 for D3(BJ) on the CPU.
- **Built another way:**
  - the space-group finder (own code, checked against spglib);
  - the Python binding (ctypes; nanobind is installed);
  - the pruned FFT (no cuFFTDx).
- **Custom CUDA, as planned:** the XC kernels, the PAW one-centre terms and the LDOS preconditioner.
- **The MRCQR sketch:** cuFFT with sign and row-selection kernels rather than a kernel of its own.

### Track 7: derivatives and verification

| Blueprint item | State |
| --- | --- |
| Meta-GGA stress (tau terms) | built, against finite differences on triclinic and spin-polarised cells |
| PAW stress (six terms) | built, against QE 7.6 |
| Dudarev DFT+U energy, potential, forces and stress, with S under PAW | built, against QE 7.6 (atomic and ortho-atomic projectors) |
| Six-layer graph, one class per file | built |
| Gates G0 to G6 | passed, except G0 for the pruned FFT (section 4) |
| Stress-test suite (five tiers) | partly. Tiers 1 and 4: 78 of 78. Tier 2: 48 of 48 since 1 Dec 2026 (LiFePO4 with U: warm starts, `adopt` with DFT+U). Tier 3: no case under the gate of 20 SCF steps (1 Dec 2026: Al(100) 23, 14 with `eig_iter_slab` 6; Al/SiO2 23, 20; Pt(111)+CO 39, 34 at best under mixing variants; section 9). Tier 5: the driver is built (`tools/acwf.py`, with k-point windows for what does not fit the card) and not run in full, by the owner's decision of 30 Nov (not needed for labelling machine-learned potentials): 22 equations of state at ACWF's mesh (median nu 0.142 with PseudoDojo 0.4) and 82 at a looser one; the data sets at hand cover 72 of the 96 elements (section 9) |

The ten silent failure modes:

| # | Trap | State |
| --- | --- | --- |
| 1 | spin-polarised meta-GGA forces and stress against finite differences | built (tests/test_mgga.py): spin-polarised Li, and distorted AFM-II FeO with unequal moments (net 0.006). On FeO the extrapolated force quotient is within 1.2e-10 Ha/Bohr and the stress quotient within 1.9e-8 Ha/Bohr^3 |
| 2 | tau stress against finite differences on a sheared cell | built |
| 3 | PAW stress at high pressure | built (tests/test_paw.py): Si2 compressed to V/V0 = 0.68 (108 GPa), its augmentation spheres 0.08 Bohr apart; against QE 7.6 the energy is 2.4e-8 Ha and the stress 3e-9 Ha/Bohr^3 apart; against the free energy's difference at constant basis, 3.6e-9 |
| 4 | symmetry on against symmetry off | built: 5 cases, plus the PAW and DFT+U ones, and AFM-II FeO with r2SCAN (tests/test_mgga.py). FeO keeps its 12 operations and runs 4 k-points against 8; energy and forces agree to 1.3e-13 Ha and 1.1e-10 Ha/Bohr |
| 5 | non-monotonic smearing: the Fermi level, and -dF/dR = F at 0.05 Ha | built (tests/test_silent_failures.py): on displaced fcc Al (4 atoms) at 0.05 Ha, the electron count holds to 1e-9 and the free energy's finite difference matches the forces to 4e-9 to 9e-9 Ha/Bohr, for Marzari-Vanderbilt, Methfessel-Paxton, Gaussian and Fermi-Dirac smearing |
| 6 | rigid translation (egg-box) | built (tests/test_silent_failures.py): a shift by whole grid steps changes E by 1e-14 Ha; a shift of (0.13, 0.27, 0.41) steps changes it by up to 4.3e-6 Ha/atom; forces and stress are bounded with it (Si, triclinic SiO, LiF with core correction) |
| 7 | mixed precision against FP64 | built: small cells (tests/test_mixed_precision.py) and Si216 at 104415 plane waves (`tools/check_precision_large.py`, a workstation job). Si216 is within 2.2e-12 eV/atom and 1.9e-8 eV/A of double precision, against the blueprint's bounds of 1e-7 and 1e-4 |
| 8 | orthogonality loss in Cholesky QR | built: the G0 ladder gate with synthetic sets from kappa 1e2 to 1e18, padded rows included (tests/test_g0_ladder.py). On these sets, Cholesky QR twice by itself failed loudly (the factorisation broke down at kappa 3e8), not silently (section 9) |
| 9 | premature convergence under heavy damping | built (tests/test_silent_failures.py): convergence needs the residual int abs(rho_out - rho_in) / N, not only the energy change. Under plain mixing at alpha = 0.05 on displaced Al, the energy criterion alone stopped after 19 steps with the forces 2.7e-5 Ha/Bohr off; with the residual, 43 steps and 2.4e-7 |
| 10 | stream races, uninitialised buffers, run-to-run bits | built: `tools/sanitize.sh` runs memcheck, initcheck, racecheck and synccheck over 8 cases, with the arena in checked mode. None of the four reports anything in the engine's kernels; racecheck finds 0 hazards (section 9). Ewald's sums are now deterministic, and five runs are bitwise identical |

## 12. NMR shielding (started 10 Dec 2026)

Owner, 10 Dec 2026: NMR shielding on the GPU, for crystals and molecules (ideally with solvent); proteins are
the main target, but first GIPAW for insulating crystals in the plane-wave engine. Allowed: GIPAW-enabled
pseudopotentials, QE-GIPAW as the oracle.

**Oracle.** QE-GIPAW 7.5 (tag `7.5`, github.com/dceresoli/qe-gipaw) in WSL `~/qe-gipaw-7.5`, built against
`~/wei-qe-7.5/source` (`make -j1`: the parallel build races). Its test suite carries NMR cases with reference
outputs (NC quartz; US and PAW cases) and norm-conserving GIPAW data sets for H, B, C, N, O, Li, Cl, Si
(`tests/NMR/pseudo`, the Troullier-Martins `*-tm-gipaw.UPF`); the JTH PAW sets in `~/loupdft_tables` carry
`PP_GIPAW_CORE_ORBITALS`. QE-GIPAW is GPL: it is run, not read for code; LoupDFT's implementation follows the
papers (Pickard and Mauri, PRB 63, 245101 (2001), norm-conserving; Yates, Pickard and Mauri, PRB 76, 024401
(2007), the sum-rule/"crystal" current and ultrasoft; d'Avezac, Marzari and Mauri, PRB 76, 165122 (2007)).

**Stages**, each gated against QE-GIPAW's printed contributions (f-sum rule, chi_bare, sigma bare / para /
dia / core / macroscopic shape, per atom):
1. GIPAW data: `PP_GIPAW_ORBITALS` (all-electron and pseudo reconstruction orbitals), core orbitals; the
   GIPAW projectors built from them.
2. A NumPy reference (`loupdft/pyref/nmr.py`): dense H at k and k +- q, direct Sternheimer solves, current,
   Biot-Savart, the on-site terms. Small cells only; it is the second oracle and fixes conventions.
3. The velocity operator on the GPU: -i grad + k plus the nonlocal commutator (d/dk of the projectors, as
   the stress code's dbeta/dG).
4. A batched Sternheimer solver on the GPU: (H_{k+q} - eps_i) u1 = -Q_{k+q} v u_i, preconditioned CG over
   all bands, k-points and the six q-shifts at once, mixed precision as the LOBPCG tail.
5. Induced current on the grid, symmetrised; induced field by Biot-Savart in G space; the G = 0 term from
   chi with the macroscopic shape; sigma at the nuclei.
6. The GIPAW para- and diamagnetic on-site terms and the core contribution.
7. Ultrasoft and PAW (the overlap's terms, Yates 2007), then molecules (isolated cells, Gamma), then a
   solvent model, then protein-sized systems.
8. (Owner's colleague, 10 Dec 2026, after stages 1-7.) Molecular GIAO shielding with PBE0 / pcSseg-2 on the
   GPU, on the Gaussian-basis side (`loupdft/molecular.py`, `native_molecular.py`): London-orbital integral
   derivatives, coupled-perturbed KS with exact exchange, the pcSseg-2 basis; oracle ORCA (the colleague's
   CPU runs) or PySCF's GIAO NMR. Base: branch `codex/native-molecular` (worktree `D:\Margraf\LoupDFT-native-molecular`, native CUDA hybrids with screened direct exchange, RI-JK, analytic forces; not merged into main on 10 Dec).
   Oracle files (owner, 10 Dec): ORCA `! PBE0 pcSseg-2 TightSCF NMR` of "alanine_32" (13 atoms, 314 basis
   functions, 32 MPI ranks, 16 min 12 s total) in `.scratch/orca_alanine32/` (inp, out, property.txt, gbw).
   Its geometry is compressed tenfold (coordinates apparently in nm read as Angstrom: nuclear repulsion
   1626 Eh, total energy +69.58 Eh, shieldings -977 to +72 ppm): a valid numerical oracle of the method,
   but not chemistry; a run with the coordinates times ten is the meaningful comparison.

Status 10 Dec 2026 (stages 1-5 in code; `src/derived/nmr.cu`, `System.nmr()`, `tests/test_nmr.py`):
- GIPAW data read in `species.cpp` and `pyref/upf.py`; core term Si 837.91, O 270.67 ppm as QE-GIPAW.
- GPU module: k + q occupied states by LOBPCG from those of k, first-order states by a batched preconditioned
  CG Sternheimer solve (34 steps to 1e-9), current by FFTs, Biot-Savart on the host; double precision.
  The k + q states use the plane waves of k (`PwBasis::Shifted`): a sphere about k + q trades plane waves at
  its edge, steps that the second difference of chi divides by q^2 (quartz chi_pGv -87/-80/-81 instead of
  -68.5 at q = 0.01, O bare off by 3.4 ppm).
- Alpha-quartz, 27 k (full shifted 3x3x3, no symmetry), 50 Ry, q = 0.01, against QE-GIPAW 7.5 (10 irreducible k):
  f-sum -47.7256/-47.7197/-47.7279 (equal to 4 digits); chi vGv -64.741 (QE -64.743), pGv -68.52/-68.62/-68.36
  (QE -68.46/-68.55/-68.29); shape 8.438 (8.43); bare Si1 tensor equal to QE's printout to 4 decimals, O bare
  23.752/23.739/23.718 (23.75/23.74/23.72); para Si -383.66 (-383.68), O -87.10/-87.12 (-87.04/-87.06);
  dia Si 4.77 (5.42), O 8.63 (7.73); totals Si 439.57 (440.18), O 224.39 (223.54).
- The dia term (resolved): the one-centre radial integrals run up to r_c only, not over the whole mesh. The AE
  and PS partial waves of the unbound (second) projector channels differ slightly beyond r_c, and the
  near-dependent pairs of a channel amplify that tail (quartz O dia 8.66 over the whole mesh, 7.80 up to r_c at
  80 Ry, single k; QE-GIPAW 7.80; Si 4.77 -> 5.42, QE 5.42). QE's dia moves with the cutoff (O 5.27 at 30 Ry,
  7.73 at 50, 7.80 at 80) through the projections alone. Para: smooth dual projectors agree with QE to 0.03 ppm
  at 80 Ry (one projector per channel, "single", misses by several ppm).
- After the fix, 27 k, 50 Ry, q = 0.01: dia Si 5.421, O 7.732 (QE 5.42 / 7.73); totals Si 440.22/440.22/440.38
  (QE 440.18/440.18/440.34), O 223.48/223.44/223.42 (QE 223.54/223.50/223.49): every atom within 0.07 ppm,
  test_nmr_quartz_matches_qe_gipaw (gate 0.1 ppm).
- GPU vs NumPy reference (1 k, 10 Ha): every term equal (test_nmr_gpu_matches_reference).
- Speed, quartz 27 k on the local RTX 5060 Ti (development only, not a benchmark; QE-GIPAW 33 s on 8 PC cores
  with 10 irreducible k): 171 s at first (k+q eigensolves 104, CG 62), then
  - the arena sized for all k in one pass (build option nmr=1) and the q = 0 response as start vectors of the
    shifted passes (u_k+q ~ u_k + q du/dk for the eigensolve, y_k for the CG): 59 s;
  - tolerances CG 1e-7, eigensolver 1e-8 (shieldings unchanged to 1e-3 ppm, chi to 1e-4): 44 s;
  - time reversal (the -q passes are the conjugates of +q on the mirrored k; results equal to 1e-6): 25 s;
  - Sternheimer by iterative refinement, PCG in single precision (an H application on the 27 k block: 133 ms in
    double, of which 118 ms the double FFTs, 12 ms in single) with residuals in double: CG 15.6 -> 3.9 s;
  - LobpcgMixed for the k + q states: eigensolves 6.6 -> 1.5 s. Now 7.9 s (eig 1.5, CG 3.9, current 2.0).
  - current from single-precision transforms (2.0 -> 0.4 s); refinement rounds to 1e-5 and no final
    double-precision check after small corrections (8 -> 5 rounds): 5.3 s.
  - symmetric wedge (kmesh + symmetry): all seven passes on the 10 irreducible k-points, tensors symmetrised
    (time reversal needs -k in the set: full meshes only): 4.4 s, equal to the full mesh to 1e-3 ppm.
  - shifted passes' first residual from H_k y0 (the q = 0 pass keeps it: on the same plane waves H_k+q - H_k is
    the kinetic and nonlocal difference, no double-precision transforms), single-precision corrections to 1e-6;
    the -q eigensolves start from u(k+q) - 2q du/dk (Newton-Schulz polar step): 8 LOBPCG steps instead of 13.
    Wedge 3.7 s, full mesh 4.7 s (aba6ea1).
- Same-host comparison, 10 Dec 2026, murphy (RTX 4000 Ada; Xeon w5-2565X, 18 cores; every job alone; a5ae3f8):
  QE 7.5 + QE-GIPAW 7.5 (MKL, 18 MPI ranks): pw.x 1.44 s + gipaw.x 17.42 s; with 2 pools 0.89 + 11.25 s (best;
  4 pools hung on trillian). LoupDFT: symmetric wedge SCF 1.06 s + NMR 4.05 s, 5.63 s for the whole process
  (Python and CUDA start included); full mesh 2.2 + 5.07 s. NMR step 2.8x faster than QE-GIPAW's best,
  end to end 2.2x. (trillian, A4000, 16 cores: QE-GIPAW 18.5 / 15.6 s with 1 / 2 pools.)
- Molecules (stage 7, first part): CH4 in an 18 Bohr box at Gamma (complex), 50 Ry: every term within 0.01 ppm
  of QE-GIPAW 7.5 (C bare 16.27, para -34.12, dia 3.72, core 200.33, total 186.50 vs 186.51; H 31.14).
- US / PAW (stage 7): equations from open restatements of Yates/Pickard/Mauri 2007 (the paper itself has no open
  copy): Speelman et al. arXiv:2504.17380, de Wijs et al. arXiv:1609.03770, Truflandier et al.
  cond-mat/0703553 (`.scratch/nmr/us_gipaw_equations.md`); QE-GIPAW US quartz references in
  `~/gipaw-runs/quartz_us` (20 / 200 Ry) and `quartz_us40` (40 / 400 Ry).
- Ultrasoft, 10 Dec evening (quartz: TM Si, rrkjus O of QE-GIPAW's tests/NMR/US):
  - engine SCF -213.14913827 Ry vs QE -213.14913831; the dense reference (`pyref/nmr.py`, generalized
    eigenproblems with the engine's screened D, q from PP_Q) reproduces the engine's eigenvalues to 6e-9 Ha.
  - terms: S in the k + q eigensolves and the Sternheimer solves (solutions S-orthogonal to the occupied
    states, residuals in the dual space), the velocity d/dk (V_nl - eps_o Q) (chi pGv / vGv within 0.02 /
    0.003 of QE), the occupied-space part -P_occ(k+q) d/dk Q u (weight 1 in the q-difference form: QE's
    para_oo; weight 1/2 gives half), the one-centre L_R Q_R response at q = 0 (QE's para_lq). QE's bare
    holds all three currents (reference: 64.076 vs 64.08).
  - GIPAW projectors and radial integrals out to rc_us (the PS orbitals of the US set differ from the AE ones up
    to 1.3 Bohr, rc = 1.0): with rc, O dia / para_lq / para_oo were 1.6 / 6.7 / 0.5 ppm off; with rc_us within
    0.04 / 0.14 / 0.01 at 20 Ry. Rejected by experiment: on-site para without the atom's own velocity (O para
    -50.8 vs -19.0), smoothing between rc and rc_us (worse for Si too).
  - At 40 / 400 Ry, 27 k (`test_nmr_ultrasoft_quartz_matches_qe_gipaw`): bare, dia, para_oo, Si para / para_lq
    within 0.01-0.04 ppm; O para -0.28 and O para_lq +0.21 (sum 0.07); totals within 0.07. At 20 Ry the
    norm-conserving quartz has the same 0.15-0.2 ppm para offset to QE (a cutoff effect of the on-site term).
  - GPU against the reference, term by term at one k-point (`test_nmr_ultrasoft_gpu_matches_reference`).
- PAW, 10 Dec night: the same code; the partial waves (PP_AEWFC / PP_PSWFC) are the GIPAW orbitals out to the
  augmentation radius cutoff_r (QE-GIPAW's rc; the mesh point at cutoff_r_index lies beyond it), projectors as
  for norm-conserving sets. Quartz with QE-GIPAW's PAW pair (tests/NMR/PAW, PBEsol-made) run in PBE at
  40 / 240 Ry: SCF equal to 1e-8 Ry, every term within 0.05 ppm, totals 0.04
  (`test_nmr_paw_quartz_matches_qe_gipaw`); GPU against the dense reference at one k-point (parametrised
  reference test). The oracle: the bundled gipaw.x (built on the modified ~/wei-qe-7.5) stops in cdiaghg
  ("S matrix not positive definite") on every PAW run, even QE-GIPAW's own test; a copy built on vanilla
  ~/qe-7.6 (`~/qe-gipaw-on76`, one XML attribute line commented out) reproduces that test's reference to
  0.01 ppm. QE also stops at ecutrho 400 with these sets; the JTH sets overlap in quartz (O 1.41 + Si 1.91 >
  3.04 Bohr) and QE's pw.x needed cg there. pyref reads PP_MESH's mesh (PAW files state a larger mesh_size).
  - Both start-up shortcuts with an overlap (10 Dec night): the H_k y0 residual adds -eps S_k+q y0 from the
    k+q projections (k-side projectors with the SCF's D); the -q start keeps S U of the +q pass beside U
    (overlap matrix (S U)^H x_+). Shieldings unchanged to 1e-5 ppm (1e-4 without time reversal vs with);
    local US quartz 40 Ry: CG 4.0 -> 3.3 s, without time reversal eig 4.18 -> 3.71 s (A/B with the start off).
  - NMR on the wavefunctions' own grid where the SCF has one (b73f286, option nmr_dual): shieldings within
    3e-4 ppm of the density-grid run.
  - Same-host comparison, 10 Dec night, murphy (RTX 4000 Ada; 18 cores; every job alone; b73f286), quartz 3x3x3
    shifted. QE-GIPAW with MKL, 18 ranks, best of 1 / 2 pools and cg / david (2 pools, david):
    US 40/400 Ry pw.x 1.15 + gipaw.x 10.20 s (bundle); PAW 40/240 Ry PBE 1.98 + 10.93 s (QE 7.6 build).
    LoupDFT symmetric wedge: US SCF 1.46 + NMR 4.60 s, 6.7-7.1 s for the process; PAW 1.72 + 5.37 s, 7.7 s.
    NMR step 2.2x (US) and 2.0x (PAW) faster than QE-GIPAW's best, end to end 1.6x / 1.7x. Full mesh (time
    reversal): NMR 7.9 / 9.2 s. Before the dual grid the US wedge's NMR step took 7.5 s (current 3.4 s).
    Scripts: murphy /mnt/homes/zwingel/nmr_bench_uspaw (bench.sh, run_qe.sh, gpu_bench.py).

Stage 8 status, 10 Dec 2026 (`loupdft/molecular_nmr.py`, `tests/test_molecular_nmr.py`; 93a4fca, 9126200):
- Built on PySCF / GPU4PySCF mean fields (as `loupdft/molecular.py`), not on `codex/native-molecular`: that
  engine is hard-wired to wB97M/def2-TZVPPD, has no response code and no GIAO integrals; GPU4PySCF (Apache-2.0)
  has the SCF, DF-JK and grid on the GPU. Owner, 10 Dec: "as accurate as ORCA, the same thing, just faster".
- `giao_shielding(mf)`: London orbitals, RKS with LDA/GGA and global hybrids; GIAO XC term on the device from AO
  values and gradients (single-precision products per block, accumulated in double); CPHF by preconditioned CG
  (only exact exchange couples: J and the XC kernel vanish for the imaginary response); GIAO two-electron terms
  exact (libcint, CPU) or density fitted on the GPU: (g mu nu|P) = -1/2 (R_mu - R_nu) x (mu r nu|P), with
  (mu r nu|P) from ordinary three-centre integrals over the Cartesian basis and its l + 1 copy. Handles
  linearly dependent bases (GPU4PySCF 1.9.3's own shielding fails there: AO count taken from the MO count).
  `shielding(symbols, positions)`: ORCA's "! PBE0 pcSseg-2 NMR" in one call.
- Water against pyscf-properties' GIAO module: 3e-6 ppm (PBE0 and PBE). DF two-electron terms vs exact:
  0.013 ppm (methanol, cc-pVTZ).
- Alanine (RDKit/MMFF geometry), PBE0/pcSseg-2 (314 functions), murphy:
  CPU PySCF exact, 18 threads: SCF 25 s + NMR 37 s. GPU4PySCF 1.9.3 on the RTX 4000 Ada, exact: 47 + 48 s
  (the Ada's FP64 is slow; its own GIAO XC and two-electron terms run on the CPU).
  LoupDFT, def2-universal-jkfit + grid level 3: SCF 2.6 s + NMR 6.4 s (XC term 0.8, GIAO J/K 3.5, CPHF 2.0),
  0.018 ppm from the exact CPU result. ORCA on this geometry: not run (input in `.scratch/orca_alanine32/
  alanine_mmff.inp`).
- ORCA's alanine_32 (compressed geometry): 16 min on 32 cores is the SCF (32 cycles, up to 187 s each; the NMR
  part 21 s). Exact PySCF (CPU and GPU4PySCF agree to 0.005 ppm) is 0.3-5.6 ppm from ORCA there, with a
  different SCF energy (69.7228 vs 69.5847 Eh; 28 of 314 functions linearly dependent).
  There the fixed fitting set fails (def2-universal-jkfit: 7 ppm, SCF energy off by 0.018 Eh) and the fitting
  metric is singular (a plain solve: 976 ppm). Since 10 Dec: pseudo-inverse of the metric, and `shielding()`
  switches to an even-tempered auxiliary set for near-singular overlaps: 19 s, 0.89 ppm from exact (grid 3).

Review of all NMR code, 10 Dec 2026 (evening; two independent read-throughs, findings checked before fixing):
- Molecular (`molecular_nmr.py`): effective core potentials were left out of h1 (PySCF adds
  -ECPscalar_ignuc): HI def2-SVP, iodine 454.42 instead of 460.09 ppm; now included (4e-7 ppm from
  pyscf.prop.nmr) and `shielding()` loads the basis's ECPs. The DF path gave NaN for shells far from the
  centroid (fitted M underflowed; analytic ratios now), the XC cross products lost digits far from the origin
  (r x R now in double), CG had no guard for a zero right-hand side and no warning when it stopped
  unconverged, and HF / RHF mean fields, open-shell refusal and a restored rinv origin were added (part of
  this from an OMP session's edits, kept). Test: `test_giao_ecp_and_open_shell` and the far-centroid,
  zero-rhs ones.
- Crystal (`nmr.cu`, `system_nmr.cu`): DFT+U ran without a guard (the k+q Hamiltonians carry no U): refused
  now; a band-gap check (HOMO below LUMO by 1 mHa at every k); the Python docstring had the tensor's index
  order transposed (it is QE-GIPAW's sigma[atom][b][a]); dead lambdas and buffers removed; the warm-start
  memory budget counts psif; the Shifted basis guard tested its own window instead of the base's.
- Not changed: the C API exposes no `mixed` / `k_chunk` / `rs_ratio`, so chunked passes and the US -q start
  without time reversal have no test (read as correct).

## 13. AMD ROCm / HIP port (started 10 Dec 2026, branch `rocm-hip`)

> **Not tested on AMD hardware.** Merged into `main` on 10 Dec 2026 at the owner's request. The HIP build
> compiles and links, but it has never run on an AMD GPU; treat its results as unverified until the checks
> in 13.5 pass on an MI-series GPU.

The owner asked for ROCm support on 10 Dec 2026. The same sources now build for AMD GPUs alongside the
CUDA build. No AMD GPU is at hand, so the HIP build has been **compiled, not run**: everything below that
concerns numerical behaviour on AMD hardware is unverified until a run on an MI200/MI300 (13.5).

### 13.1 Inventory (what the engine takes from CUDA)

| Area | What is used | Where |
| --- | --- | --- |
| Runtime | malloc/free (device, page-locked host), async copies and memsets, one stream per Device, device properties and attributes, `cudaStreamGetId`, `cudaFuncSetAttribute` (dynamic shared memory above 48 KiB) | `core/arena.cu`, `core/device.cu`, `operators/fused_x.cu`, `solvers/scf.cu` |
| CUDA graphs | stream capture (thread-local mode), instantiate, launch, destroy | `operators/hamiltonian.cu` (apply_graph) |
| cuBLAS | `Dgemm`, `{S,D,C,Z}gemmStridedBatched`, `{C,Z}trsmBatched`, get/set stream | `numerics/blas.cu`, `numerics/dense_batched.cu`, `core/device.cu`, molecular code |
| cuBLAS FP64 emulation (CUDA 13) | math mode, emulation strategy, fixed-point mantissa control | `core/device.cu` (GEMM emulation modes 1 to 3, default 3) |
| cuFFT | `MakePlanMany` (3-D, 2-D slabs, strided 1-D x lines), user work areas, Z2Z/C2C/D2Z/Z2D, plan cache in Device | `numerics/fft3d.cu`, `numerics/sketch.cu`, `core/device.cu` |
| cuSOLVER | 64-bit generic API: `XsyevBatched` (real/complex, single/double), `Xsyevd`, `Xsyevdx` (index range), `Xpotrf`, `Xtrtri`; legacy `ZpotrfBatched`, `Dsygvd` | `numerics/dense_batched.cu`, `solvers/molecular_scf.cu` |
| Warp intrinsics | `__shfl_xor_sync` (xor masks 1 to 16), `__ballot_sync` + `__popc` | `operators/fused_x_generated.cuh` (generated), `operators/fused_x_108.cuh`, `solvers/random_start.cu` |
| Device lambdas | `[=] __device__` through `parallel_for` / `reduce_*` (nvcc `--extended-lambda`) | everywhere |
| Device math | `__dmul_rn`, `__dadd_rn`, `__dsub_rn`, `__ull2double_rn`, `__float_as_int`, `atomicAdd`, `atomicMax` (int) | `solvers/random_start.cu`, `solvers/lobpcg_mixed.cu`, others |
| Hand-written FFT kernels | 108-point x transforms (`fused_x_108.cuh`, `block_fft108.cuh`) and the FP32 108x108 plane in 93 KiB of shared memory (`plane_fft108.cuh`) | `operators/` |
| PTX / tensor cores | **none**: no inline `asm`, no `mma`/`wmma`, no cuFFTDx/cuBLASDx | |

Warp-size audit: every lane exchange works inside a group of 32 consecutive threads (lane = thread mod 32,
xor masks below 32, ballots counted per 32-thread group, 32-thread "warp" counters in shared memory). The
block reductions use shared memory trees only. `parallel_for`'s 256-thread blocks keep 32-aligned index
groups together. So the kernels do not depend on the hardware wave size as long as the exchange primitives
stay inside a 32-lane group, which is what the port enforces (13.2). Block sizes are 128, 256, 288 and
448 threads; 288 and 448 are not multiples of 64, so on wave64 the last wavefront of a block runs half
empty (a cost, not an error).

### 13.2 The portability layer

- `src/core/gpu_api.hpp` (L0) is the one header that names the vendor libraries. The engine calls
  `gpu*` (runtime, graphs), `gpublas*` / `GPUBLAS_*` (BLAS) and `gpufft*` / `GPUFFT_*` (FFT); the header maps
  them by macro to cudart/cuBLAS/cuFFT, or with `LDFT_HIP` to the HIP runtime, hipBLAS and hipFFT. The CUDA
  build therefore compiles exactly the calls it compiled before.
  Helpers where the APIs differ: `gpu_fp64_ratio` (HIP's attribute is CUDA-only: from the gfx name, 1 for gfx90a, 2 for gfx908/
  gfx94x/gfx95x, 16 for RDNA2, 32 for RDNA3/4), and the two lane primitives `shfl_xor32` and `ballot32`,
  which confine an exchange to the caller's 32-lane group on wave64 (CDNA: `__shfl_xor(v, m, 32)`; the
  64-bit ballot shifted by `__lane_id() & 32`) and wave32 (RDNA) alike. No `__shfl*_sync` or
  `0xffffffff` mask is left outside this header; the FFT generator (`tools/fftgen/gen_fused_x.py`) emits
  `shfl_xor32` and reproduces `fused_x_generated.cuh` byte for byte.
- `src/core/gpu_handles.hpp`: opaque handle types (`GpuStream`, `GpuBlasHandle`, `GpuSolverHandle`,
  `GpuFftHandle`) for headers that host-only units include (`Device`, `Fft3d`). The cuFFT handle is an int,
  the hipFFT handle a pointer: `Device::FftPlan` and `Fft3d` hold `GpuFftHandle`.
- Dense solvers: cuSOLVER's 64-bit generic interface and `XsyevBatched` have no hipSOLVER twin, so the
  GPU LAPACK work is behind `numerics/dense_solver.hpp` with one backend per vendor:
  `dense_solver_cuda.cu` (the former cuSOLVER code of `dense_batched.cu`, moved unchanged) and
  `dense_solver_rocm.cu` (rocSOLVER: `{s,d}syevd_strided_batched`, `zheevd_strided_batched`, `dsyevd`,
  `dsyevdx` for the index range, `{d,z}potrf`, `{d,z}trtri`, `zpotrf_batched`, `dsygvd`). Each file is
  empty on the other platform. `dense_batched.cu` keeps the host-LAPACK paths and the dispatch.
  In the HIP build `Device::solver()` is a rocBLAS handle on the Device's stream.
- CUDA-only, with the portable fallback: cuBLAS FP64 fixed-point emulation (`LDFT_GEMM_EMULATION`). Under
  HIP every emulation mode runs native FP64: `begin_gemm` never switches, `calibrate_gemm_emulation`
  returns 1e300. (CDNA runs FP64 GEMMs on its matrix cores natively, so nothing is lost there.)
  The 108x108 shared-memory plane (`LDFT_FFT108_COOP=3`) needs 93 KiB of LDS per block; MI200/MI300 have
  64 KiB, so the existing availability check sends it to the library path there.
- `types.hpp`: `LDFT_HD` also under `__HIPCC__`. Device lambdas need no flag under HIP-Clang.
- `LDFT_HIP_BOUNDS(n)` (gpu_api.hpp): `__launch_bounds__(n)` in the HIP build only, on the kernels whose
  block size is fixed (`parallel_for` 256, reductions 128, `cooperative108` 128, `block108` 288); without
  it HIP-Clang assumes 1024-thread blocks and starves CDNA of registers (13.4). A new fixed-size kernel
  should carry it; `pf_kernel`'s must match `kParallelForBlock`.

### 13.3 The HIP build

`tools/build_hip.sh` (Makefile `GPU=hip`): hipcc (`-x hip`, `-DLDFT_HIP`) for the `.cu` files, g++ for the
`.cpp` files, one fat library for `HIP_ARCH` (default `gfx90a,gfx942,gfx1100`: MI200, MI300, RDNA3) in
`$LOUPDFT_BUILD/gfx90a-gfx942-gfx1100/libloupdft.so`, linked against hipFFT, hipBLAS, rocSOLVER, rocBLAS
and the HIP runtime. The Python package loads it with `LOUPDFT_ARCH=gfx90a-gfx942-gfx1100` (or
`LOUPDFT_LIB`). The CUDA build (`tools/build.sh`) is unchanged.

Toolchain used: ROCm 7.2.4 from repo.radeon.com in WSL (Ubuntu 24.04; compile-only packages hipcc, hip-dev,
rocm-llvm, hipblas-dev, hipfft-dev, rocsolver-dev, rocblas-dev; installed 10 Dec 2026 with the owner's
go-ahead).

### 13.4 Verification (10 Dec 2026)

- CUDA, behaviour unchanged by construction: the `gpu*` names are macros for the same calls, the cuSOLVER
  code moved verbatim, the FFT handle is still an int, `LDFT_HIP_BOUNDS` is empty. Speed was not timed
  (nothing in the generated code changes). Build for `sm_120` clean (no new warnings).
  Targeted files on the local 5060 Ti (FFT and its 108-point kernels via `test_fused_k`, the Cholesky
  ladder, eigensolvers and their edge cases, CUDA graphs, GEMM emulation, the device pool, the random
  start with its ballot, host LAPACK, Gamma-point real wavefunctions, both molecular suites): 217 passed,
  2 skipped. Full suite on a workstation (`ARCH=sm_86 tools/ws_test.sh`, trillian's RTX A4000, commit 037a4a6):
  683 passed, 2 skipped, 1 failed: `test_device_pool.py::test_the_next_system_of_the_same_shape_takes_every_plan`
  counted 2 pooled devices instead of 1. The file alone passes (4 of 4, murphy): a device released by an
  earlier test's System when the garbage collector runs lands in the pool during the test, an ordering
  effect of the suite, not of the port (the pool code is unchanged but for the `gpu*` names). (The first
  attempt built `sm_89` and landed on trillian, whose A4000 is `sm_86`: no kernel image; the script's
  default ARCH does not follow the host it picks.)
- FFT generator: `tools/fftgen/gen_fused_x.py` reproduces `fused_x_generated.cuh` byte for byte.
- HIP: ROCm 7.2.4 (hipcc on clang 22) compiles every source and links `libloupdft.so` for gfx942 alone
  and for gfx90a + gfx942 + gfx1100 in one library (50 MB), with no undefined symbols (`ldd -r`). The
  HIP compile found one real issue, now fixed for both builds: HIP-Clang inferred the implicit virtual
  destructor of the explicit `Lobpcg<R>` instantiations as host+device (std::vector's destructor is
  host-only), so `~Lobpcg` is now defined out of line. The rocSOLVER, hipBLAS, hipFFT and HIP runtime
  names were checked against the installed headers (e.g. `hipStreamGetId` exists in HIP 7.2, the FP32/FP64
  ratio attribute is CUDA-only).
- HIP with the NVIDIA backend (`HIP_PLATFORM=nvidia`) was not tried: rocSOLVER has no NVIDIA backend, and
  AMD's apt repository ships hipBLAS/hipFFT built for ROCm only, so the dense solver backend could not run
  that way anyway.
- Offline register census (hipcc `-Rpass-analysis=kernel-resource-usage`, no GPU needed): without launch
  bounds HIP-Clang compiles a kernel for 1024-thread blocks, which caps CDNA at 128 VGPRs per lane; 302 of
  the 318 kernels of `operators/fused_x.cu` spilled on gfx942 (up to 5 KB of scratch per lane) and 5 of
  11 in `xc_grid.cu`. `LDFT_HIP_BOUNDS(n)` (empty in the CUDA build) now states the real block size of
  `parallel_for` (256), the reductions (128), `cooperative108` (128) and `block108` (288). After it:

  | Target | fused_x kernels spilling | max scratch (B/lane) | xc_grid spilling |
  | --- | --- | --- | --- |
  | gfx90a | 98 of 318 | 3840 | 0 of 11 |
  | gfx942 | 103 of 318 | 3740 | 0 of 11 |
  | gfx1100 (wave32) | 205 of 318 | 4724 | 5 of 11 |

  The rest are `parallel_for` kernels of the long generated x transforms (complex double, up to 108
  points in registers), which want more than 256 VGPRs per lane on AMD; LOBPCG and the wavefunction FFT
  kernels do not spill. The lane-split (coop) variants or a split of the longest lengths are the AMD
  tuning work (13.5, item 7).

### 13.5 Not verified (needs an AMD GPU) and what remains

1. **Nothing has run on AMD hardware.** No result of the HIP build has been compared with the CUDA build
   or with QE. First step on an MI210/MI250/MI300 node: `tools/build_hip.sh` with its target, then the
   targeted files of 13.4 and the full suite with `LOUPDFT_LIB` set.
2. The wave64 argument of 13.1 (exchanges stay in 32-lane groups; half-empty last wavefronts in 288- and
   448-thread blocks) is reasoned, not tested; `test_fused_k.py` and `test_random_start.py` on gfx90a/
   gfx942 (wave64) and gfx1100 (wave32) test it.
3. rocSOLVER backend: argument order, eigenvector layout of `syevdx` (`Z`, `ldz = n`), the 32-bit
   `rocblas_int` info arrays, and the work memory, which rocSOLVER takes from the rocBLAS handle's own
   pool (growing it by `hipMalloc`, a device-wide synchronisation, outside the arena's accounting).
   `heev_workspace_bound` is cuSOLVER's figure. Accuracy of rocSOLVER's batched `syevd` against cuSOLVER's
   `XsyevBatched` on the LOBPCG Rayleigh-Ritz matrices is unknown.
4. hipFFT on rocFFT: user work areas with auto-allocation off, the strided x-line plans of the pruned
   transform (stride = batch), and plan-creation cost (rocFFT may compile kernels at run time on first use;
   the Device plan cache keeps them).
5. HIP graphs: whether hipBLAS/hipFFT/rocBLAS calls inside `Hamiltonian::apply_graph` can be captured.
   If capture fails the code falls back to plain launches (by design), so it costs speed, not results.
6. Precision schedule: `fp64_ratio` comes from a table of gfx names (1 for MI200, 2 for MI100/MI300,
   16/32 for RDNA), which decides the `slow_fp64` paths in `scf.cu`, `system.cu` and `paw.cpp`. GEMM
   emulation modes are accepted and run native FP64; `test_gemm_emulation.py` expects cuBLAS emulation
   and should be skipped under HIP.
7. Speed: nothing measured. Known costs: the 108x108 LDS plane path is off (64 KiB LDS), `atomicAdd` on
   doubles is a CAS loop unless built with `-munsafe-fp-atomics` (gfx90a), half-empty wavefronts in 288/
   448-thread blocks, and the generated FFT kernels' register use on AMD (13.4: about a third of the fused x kernels still spill on CDNA, two thirds on RDNA3).
8. Python: the package finds the HIP library with `LOUPDFT_ARCH=gfx90a-gfx942-gfx1100` or `LOUPDFT_LIB`;
   the tests have no HIP-specific skips yet (item 6).
9. Hardware access: the workstations, Colab and Modal offer NVIDIA GPUs only. An AMD run needs an MI-series
   node (a cluster with MI250X/MI300A, or AMD's developer cloud); the owner's decision.

### 13.6 NMR in the HIP build (10 Dec 2026)

- Crystal GIPAW (`derived/nmr.cu`, `api/system_nmr.cu`): builds unchanged for gfx90a, gfx942 and gfx1100;
  `ldft_system_nmr` and `nmr_shielding` link with no undefined symbols. All 44 kernels go through
  `parallel_for` / `reduce_*` (launch bounds, no warp intrinsics); census with
  `-Rpass-analysis=kernel-resource-usage`: no scratch (spills) on any of the three, at most 46 VGPRs. The
  dense solves use the rocSOLVER backend; the FFTs hipFFT. Compiled, not run (13.5).
- Molecular GIAO (`loupdft/molecular_nmr.py`): our code on CuPy arrays; the mean field, AO values on the grid
  and three-centre integrals come from GPU4PySCF, whose AMD support is preliminary (pyscf/gpu4pyscf PR 1042,
  tested by its authors on MI300X and W7800). On AMD today: `shielding(..., device="cpu")` (PySCF mean field,
  NumPy response) works anywhere; the GPU path needs CuPy-ROCm plus that GPU4PySCF build, untested here.
  Replacing GPU4PySCF by the native molecular engine (owner, 10 Dec: taken over from the Codex branch
  `codex/native-molecular`) removes that dependency.

## 14. Native Gaussian engine for molecular NMR (started 10 Dec 2026)

Owner, 10 Dec: replace GPU4PySCF in `loupdft/molecular_nmr.py` by our own code; the Codex branch
`codex/native-molecular` is handed over (its uncommitted work checkpointed there as 1eed8ae). A survey of
that engine (10 Dec) found it built around one case: def2-TZVPPD for CHNO compiled in as tables, the
spherical transform to l = 3, wB97M only, exchange from occupied orbitals only (no antisymmetric trial
densities), one thread per Cartesian quartet. So a new general module, with that branch's pieces reused
where they carry over (Boys / Hermite device routines, Treutler-Becke partition and tile screening, CDIIS,
out-of-core factor I/O) and main's `operators/xc_functional.hpp` (LDA, PBE as host/device templates).

What molecular_nmr needs and the stages, each gated against PySCF on the CPU:
1. Basis at runtime: shells (l, exponents, contraction, centre) from a PySCF `Mole` (PySCF stays the basis
   and ECP parser on the host); spherical transform for any l. Gate: AO overlap, kinetic, nuclear to 1e-12.
2. Shell-batched two- and three-centre Coulomb integrals (Rys quadrature) to l = 5 on the orbital side
   (the raised basis of the GIAO terms) and the auxiliary sets' l; DF-J and DF-K for any density (also
   antisymmetric, hermi=2). Gate: int3c2e / int2c2e to 1e-12, J/K matrices to 1e-10.
3. Grid (PySCF level 0-9: Treutler radial, NWChem pruning, Becke partition with Treutler radii, all
   elements) and AO values plus gradients on it; XC for LDA, PBE, PBE0, B3LYP (B88, LYP, VWN5 generated
   like the other functionals). Gate: E_xc and V_xc to 1e-10 against PySCF's numint on its own grid.
4. RKS SCF: SAD or core guess, CDIIS, density fitting, ECPs (integrals from PySCF on the host at first),
   returning a mean-field object with what `giao_shielding` reads (mo_coeff, mo_occ, mo_energy, mol, xc,
   get_k, grids, numint). Gate: energy to 1e-8 Eh against PySCF DF-RKS.
5. `molecular_nmr` on the native mean field and integrals (no GPU4PySCF import); shieldings to 1e-3 ppm of
   the GPU4PySCF path; timing on a workstation against GPU4PySCF; HIP compile.

Progress, 10 Dec (all on main):
- 8d9789e Rys roots and weights (Stieltjes on a 160-point Gauss-Legendre rule, Chebyshev tables to T = 100,
  Laguerre asymptotics beyond; moments to 1e-13, up to 12 roots) and the three-centre kernel; 3c against
  libcint int3c2e_cart to 1e-11 relative.
- 107d8b0 DF J/K (`GtoDf`, B = W (Q|mn) with W the pseudo-inverse square root of the metric, eigenvalues
  above 1e-9); 5ac4792 grid XC on PySCF's grids (LDA, PBE, scaled parts); 32ebf94 `NativeRKS`
  (`loupdft/gto_scf.py`: minao guess, DIIS, ECPscalar from PySCF): energies to 1e-8 Eh, mo_energy to 1e-6.
- 2b2d9fc stage 5: `GtoDf::giao_jk`, `giao_shielding(NativeRKS)` with every response K from factored
  densities, `shielding(..., device="native")`. Water cc-pVTZ against the PySCF DF path: PBE0 4e-5,
  PBE 6e-5, HF 1.1e-4 ppm. GPU4PySCF is no longer needed for molecular NMR.
- Speed (alanine, pcSseg-2 / def2-universal-jkfit, grid 3, murphy RTX 4000 Ada; GPU4PySCF: shielding()
  8.8 s, NMR part 6.3 s): first native run 43 s (CPHF 21 s from unoptimised np.einsum: 494f11d, now 1.3 s);
  B in [n][P][m] layout (045339d), per-shell spherical transforms (fc150e1), the 3c kernel with shared
  1-D tables per root and m >= n pairs (fd3a387), raw and dipole integrals in one pass (274ee46), grid
  chunks with shell screening (5b7dd6f), XC density from C sqrt(occ) and chunks of 4096 (11c0afe).
  Now (11c0afe, second of two runs in one process): shielding() 6.67 s = DF build 0.56 + SCF 3.12 (16
  cycles; per cycle vxc 0.17, K 0.03, J 0.004 s) + NMR 2.81 (GIAO XC 0.86, GIAO J/K 0.59 of which 3c
  0.43, CPHF 1.26 for 6 iterations). The 3c integrals went from 1.61 / 5.24 s (build / GIAO) to 0.28 /
  0.43 s. Isotropic shieldings equal GPU4PySCF's to 1e-3 ppm. Phase times: `LOUPDFT_GTO_PROFILE=1`.
- HIP (11c0afe): the library with the gto files links for gfx90a, gfx942, gfx1100 with no undefined
  symbols; 32-lane syncs through `sync32()` (gpu_api.hpp). The 3c kernels: 255-256 VGPRs on gfx942, no
  scratch; the grid's AO kernel spills 912 B per lane (cv[4][28], dynamically indexed). Not run on AMD.
- Second round (67d05fc, fe9074b, e3cdb8b, 17edae7, 87eaf85): full Fock of the guess and no rebuilds after
  convergence; the GIAO XC from three symmetric T^a (0.86 -> 0.29 s); the CPHF exchange with B Co cached and
  three directions per product (1.26 -> 0.45 s); SCF gradient criterion max |FDS - SDF| < 1e-7 for
  shieldings (at 1e-6 they sit 2e-3 ppm off; 14 cycles); the first cycles on grid level 0 until 1e-3
  (SCF 2.67 -> 2.27 s). cuBLAS dsyr2k was tried for the symmetric XC matrices and reverted (64cff6f):
  twice slower than the full GEMM on this card.
  Now (87eaf85): shielding() 4.51 s against GPU4PySCF 8.79 s = DF build 0.55 + grids 0.13 + SCF 2.26
  (6 coarse + 10 fine cycles) + NMR 1.43 (GIAO J/K 0.59, CPHF 0.45, GIAO XC 0.29); isotropic shieldings
  within 7e-4 ppm of GPU4PySCF. Full suite on 5560080: 718 passed, 2 skipped (murphy).
- Open: per fine cycle vxc 0.18 s (the V GEMM and the density product at FP64 peak); the 3c integrals of
  the GIAO terms (0.43 s); the AO kernel's spill; B3LYP; native grids; pair screening for large molecules.
- Third round (11 Dec; 3d087a7 .. fdcfa09), all timed on murphy, shieldings unchanged to 2e-4 ppm:
  - own skinny kernel for the density product Phi X (3d087a7: 0.072 -> 0.039 s per call); primitive pairs
    with |K_ab c_a c_b| < 1e-15 skipped in the 3c kernel (5416340: build 3c 0.34 -> 0.27, GIAO 3c
    0.53 -> 0.42 s on trillian);
  - B in packed m >= n storage, K through per-block unpacking (2d4e02e): half the memory, so ala4
    (43 atoms, nao 1064) fits a 20 GB card; half the fit_W product;
  - single precision where errors are later corrected: K and the XC product in FP32 until max |[F, D]| <
    1e-5 (24555ed, 9658c0b); after that incremental K and XC: K_ref and V_ref of the switch-point density in
    FP64 once, later cycles add FP32 products of the change only (orbitals aligned by a polar rotation;
    1563ce6, a8701e9); CPHF by FP32 CG plus FP64 iterative refinement with one FP64 apply (99fbb32,
    c5910ad). Energies equal the FP64 SCF to 1e-10 Eh;
  - cuBLAS's FP64 emulation (CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH, modes 1-3) gave nothing on these
    products (fit_W unchanged, eager mode much slower); our own Ozaki-I scheme instead (cbce19e,
    numerics/ozaki.cu): eight 7-bit slices, one exact INT8 product per slice diagonal (8 per DGEMM),
    INT8 211 TOP/s vs FP64 0.4 TF/s on the RTX 4000 Ada; on by default where the single/double ratio is
    >= 16. Wins on square-ish products (fit_W, vxc_giao 1.29 -> 0.56 s, GIAO vk 0.49 -> 0.17 s on
    caffeine), about even on products with ~50 columns (the slicing passes cost as much as the DGEMM).
  Now (fdcfa09), shielding() PBE0/pcSseg-2:
    alanine (13 atoms, nao 314)  4.21 -> 2.80 s   (GPU4PySCF 8.79 s)
    caffeine (24 atoms, nao 644) 36.6 -> 17.3 s   (DF build 2.3, SCF 6.9, GIAO J/K 4.1 of which 3c 2.4,
                                                   CPHF 1.7, GIAO XC 0.56)
    ala4 (43 atoms, nao 1064)    181 -> ~60 s     (SCF 22.6, GIAO J/K 15.8 of which 3c 8.0, DF build 8.8)
  Full suite on 99fbb32: 722 passed, 2 skipped. The GPU4PySCF-backed `device="gpu"` path runs out of
  memory in jk_giao_df for caffeine (not the native path).
- Memory modes & GIAO 1-centre skip (`885ecd9`, `coraline` RTX A4000 `sm_86`, PBE0/pcSseg-2, `def2-universal-jkfit`,
  grid 3): pinned-host work arrays (`set_work_host`), split `B` with deferred `J` (`coulomb_defer`/`coulomb_take`),
  and direct recomputation (`set_direct`); `giao_jk` skips one-centre shell pairs (`LOUPDFT_GIAO_SKIP_ONE_CENTER=0`
  keeps them). `shielding()` wall times: caffeine `03536c7` `11.12 s` -> `885ecd9` auto `10.88 s` (`-2.1%`),
  `hw` (`work_host`) `11.28 s` (`+3.7%`), `direct` `108.87 s` (`10.0x`, `<=1e-4 ppm`); ala4 `03536c7` `44.61 s` ->
  `885ecd9` auto (`B` on device, `work_host`) `43.10 s` (`-3.4%`), `hwsplit` (7.55 GiB arena) `52.06 s` (`+20.8%`),
  `direct` `450.36 s` (`10.3x`, `<=3e-4 ppm`).
- Opt-in localized-orbital exchange `k_local` (`0e6440b` + `dpstrf` rank/empty-guard fixes, `murphy` RTX 4000 Ada
  `sm_89`, PBE0/`pcSseg-2`/`def2-universal-jkfit`, grid 3): Cholesky-localized occupied orbitals (`localize_occ`)
  grouped by leading atom with AO domains (`NativeRKS(k_local=thr)` / `LOUPDFT_GTO_LOCAL_K`). Accurate vs dense DF
  (caffeine `max|d_iso| <= 0.0001 ppm` at `1e-5..1e-8`; ala4 `<= 0.0002 ppm` at `1e-8`, `<= 0.0003 ppm`,
  `dE = -1.60e-8 Eh` at `1e-6`, `<= 0.0066 ppm` at `1e-5`), but 3-8x slower at 24-43 atoms (caffeine SCF
  `3.84 -> 12.06 s`, isolated K FP64 `271 -> 804 ms`, FP32 `12.7 -> 149.6 ms`; ala4 SCF `15.30 -> 68.72 s`, isolated
  K FP64 `1165 -> 5455 ms`, FP32 `127 -> 1068 ms`): diffuse `pcSseg-2` fills `mean_nb/nao = 0.98-1.00`,
  `mean_nm/nao = 1.00`, per-group re-gathers and `ng` separate `nm x nm` GEMMs multiply `T @ T^T` work, and
  `k_local` bypasses incremental FP32; kept opt-in.
- Opt-in seminumerical exchange (`COSX / sn-K`, `dead21c`, `src/operators/gto_snk.{hpp,cu}`): grid evaluation in
  Cartesian AOs with analytic 1/r potential integrals (`GtoSnK`, Neese et al., Chem. Phys. 356, 98 (2009);
  overlap fitting `Q = S S_num^-1`, Izsak & Neese, J. Chem. Phys. 135, 144105 (2011); screening Helmich-Paris
  et al., J. Chem. Phys. 155, 104109 (2021) / Laqua et al., JCTC 16, 2046 (2020)) for SCF and CPHF exchange
  while keeping `giao_jk` on dense DF (`NativeRKS(k_method="cosx")` / `LOUPDFT_GTO_K=cosx`). Timed on `trillian`
  (RTX A4000 `sm_86`, PBE0/pcSseg-2, `def2-universal-jkfit`, grid 3): caffeine L0 `12.59 s` (`<=0.052 ppm`), L1
  `20.75 s` (`<=0.007 ppm`); ala4 L0 `39.95 s` vs DF `42.78 s` (`<=0.052 ppm`), L1 `61.13 s` (`<=0.010 ppm`);
  measured K scaling `O(N^1.67)` vs DF `O(N^3.28)`. These are historical opt-in measurements.
  On 83-atom `ala8` (`nao=2064, naux=3865, nocc=157`, `murphy` `sm_89`, `B=61.37 GiB` split `651/3865` GPU +
  `51.03 GiB` pinned host, `work_host=True`, 18 cycles, `9052ecf`): Dense DF `k_time 94.84 s`, `scf 125.87 s`,
  wall `206.82 s` (`df_build 76.86 s`); COSX L0 `k_time 19.60 s` (`4.84x` faster K), `scf 94.74 s` (`-24.7%`),
  wall `175.34 s`, `dE/atom +2.3e-5 Eh`; COSX L1 `k_time 65.89 s` (`1.44x` faster K), `scf 141.83 s`, wall
  `223.05 s`, `dE/atom -5.7e-6 Eh` (separate host-B `get_j` passes add `~45 s` under COSX vs Dense DF's
  `defer_j`/`take_j` piggyback).
- Opt-in Local Density Fitting (`gto-ldf` @ `5c79ee4`, `src/operators/gto_ldf.{hpp,cu}`): sparse
  pair-domain fit `C` (`fit_method="local"` / `LOUPDFT_GTO_FIT=local`; Merlot et al., J. Comput. Chem. 34,
  1486 (2013); Manzer, Epifanovsky & Head-Gordon, JCTC 11, 518 (2015); Wirz, Reine & Pedersen, JCTC 13,
  4897 (2017)) with direct GPU-screened 3c global DF-J (`coulomb_3c_j_{fit,build}_pairs`, Dunlap et al.,
  JCP 71, 3396 (1979)). Exact stored fit memory (`sparse_bytes` vs `dense_bytes`): `caffeine` `2064 ->
  715 MB` (`2.89x`), `ala4` `9015 -> 1482 MB` (`6.08x`), `ala8` `65893 -> 4562 MB` (`14.44x` smaller,
  build `13.41 s` vs `76.86 s` dense). Accuracy vs dense DF (PBE0/pcSseg-2): `caffeine` `+5.9e-7 Eh/atom`
  / `<= 0.031 ppm`, `ala4` `+1.5e-6 Eh/atom` / `<= 0.042 ppm`. `leeloo` timings: `caffeine` `34.1 s` vs
  `14.6 s` dense, `ala4` `98.6 s` vs `47.3 s` dense (direct 3c-J dominates SCF while local K is
  `~29 ms/cycle`; composes with `k_method="cosx"`).
- **Native molecular selection (11 Dec):** `NativeRKS` and `shielding(..., device="native", scf_options=...)`
  resolve `fit_method` (`auto`, `dense`, `local`) and `k_method` (`auto`, `df`, `cosx`) before the fit.
  A keyword wins over `LOUPDFT_GTO_FIT` or `LOUPDFT_GTO_K`; omitted/`None` reads the environment, default
  `auto`. With either method pinned, the other `auto` means dense or DF. Stand-alone `DensityFit` always
  defaults to dense (`LOUPDFT_GTO_FIT=local` is explicit). Explicit COSX retains grid 1 unless
  `cosx_grid_level` or `LOUPDFT_GTO_COSX_GRID` is set. `NativeCalculator` pins dense DF; explicit approximations and
  gradients of local DF, COSX or localized K are rejected. No automatic change to TenXC or distributed runs.
  `LOUPDFT_GTO_DIRECT`, `LOUPDFT_GTO_HOST_B`, `LOUPDFT_GTO_HOST_WORK` (`0`/`1`) or a device-column budget
  `LOUPDFT_GTO_B_DEVICE_GIB` disable method selection. Contradictory placement requests are errors.
- **No speed threshold.** Only if both stored DF and the exact direct recomputation plan exceed the
  memory budget, try local + tuned COSX, with a warning and `mf.fit.auto_reason`. Otherwise retain dense
  (including direct recomputation). Eligibility: neutral closed-shell H/C/N/O, spherical pcSseg-2,
  def2-universal-jkfit, PBE0, 314–2064 AOs, grid 3 after level 0 at `1e-2`, single switch `1e-4`, default
  screening and domains, no localized K or neural residual hook. The tuned COSX grid uses pruned (20,50) H and (25,194) heavy atoms.
  This envelope is a memory policy, **not** a universal error guarantee. Use `dense` + `df` for strict DF.
  SCF-only rescue does not authorize later GIAO: use `shielding` to budget the NMR peak.
- **Peak budget:** free GPU minus max(1 GiB, 10% total); 80% of host `MemAvailable` (bounded by remaining
  cgroup v2 RAM) less metric, DIIS and host response allowance. Unknown availability disables rescue.
  Dense B is rounded to full unpack blocks
  with two staging slots; BY and GIAO BC' each cost `8 nao naux nocc` bytes. Local K also needs cubic
  `M H(Y)` and can cache a float copy of C, so local K is never chosen automatically. Local + COSX instead
  budgets unscreened domain C and indices, host domain inverses, the arena, Cartesian and spherical right
  factors, and pinned BC' for GIAO. One complete auxiliary shell must fit in 45% of the remaining GIAO
  arena. XC AO and COSX double/float AO caches allocate only out of spare device space, respecting the
  same reserve. These are conservative estimates, not measured per-system peak guarantees.
  Example: alanine (314 AOs, 582 auxiliary, 24 occupied), **3 GiB device / 8 GiB host after reserves**:
  all-device dense arena `3,259,497,840 B`, streamed `4,493,326,912 B`, direct `4,032,801,952 B`,
  local + COSX `2,564,827,538 B` mandatory device including C and right factors, `104,422,680 B`
  host (five workers). At 4 GiB device the stored fit wins. This is sizing arithmetic, not a GPU cap
  experiment. With pinned work and AO caches disabled, actual local + tuned COSX gave `4.02e-6 Eh/atom`
  absolute error and `0.007573 ppm` max difference from dense, 16 cycles.
- **Correctness gates:** early local J uses FP64 for bounds ≥`1e-4` and FP32 down to `1e-9`; the switch
  stores an entirely FP64 reference. Later updates use its fixed density, not the preceding approximate
  matrix (FP32 only below `1e-8`, skip below `1e-13`). Ala4 mixed vs FP64: `1.26e-10 Eh`, both 18 cycles.
  COSX evaluates **both** density products before its one-sided quadrature and final projection. On alanine
  (314 AOs), max update error vs two full K calls fell from `2.04e-8` to `1.26e-12` (`2.06e-10` single);
  antisymmetric error vs explicit `XYᵀ−YXᵀ` from `3.15e-3` to `3.55e-14` (single relative `1.12e-7`).
  Incremental vs direct tuned-grid SCF: `1.14e-12 Eh`, `0.000021 ppm` max isotropic difference, 16 cycles.
  Versus dense DF, corrected tuned COSX / local + COSX: `0.00761` / `0.00757 ppm`, both `−4.02e-6 Eh/atom`.
- **Historical timings only** (`d6b68e8` operator): dense vs tuned COSX SCF + NMR was `13.91 / 18.47 s`
  on caffeine and `47.25 / 49.24 s` on ala4 (`0.0136 / 0.0162 ppm` max differences). Ala8 split B was
  `234.22 / 212.80 s` for SCF alone, **not NMR**. The old update and response inferred the reverse term
  by transposition; finite-grid overlap fitting does not have that symmetry. These are not timing or
  accuracy gates for the corrected operator; no speed crossover is inferred.
- Open: the 3c Rys kernels (GIAO 3c is now the largest NMR item); the remaining FP64 skinny products;
  B3LYP; native grids; pair screening for large molecules; the AO kernel's spill.

## 15. Several GPUs (started 11 Dec 2026, branch `claude/multi-gpu-b7ed98`)

The owner asked for multi-GPU support on 11 Dec 2026, for CUDA and ROCm, in the plane-wave SCF, the crystal
GIPAW NMR and the native molecular (GTO) NMR engine. Requirements: one GPU bit for bit unchanged and no
extra cost; several GPUs equal to one to 1e-10 Ha and 1e-3 ppm; tests in the suite; strong scaling on
2/4/8 GPUs; the HIP build still compiles for gfx90a / gfx942 / gfx1100.

### 15.1 Design (fixed 11 Dec 2026)

**Process model: one process, one host thread per GPU ("rank").** The engine is driven through ctypes from
one Python process, every Device already owns its stream, handles and arena, and systems already run side
by side from host threads (loupdft/concurrent.py). So a calculation over G GPUs is G ranks in one process,
each a host thread bound to its GPU (gpuSetDevice), each with a Device of its own. No MPI. Several nodes
would need a launcher and NCCL's unique-id exchange on top (15.5: not in this stage).

**`core/comm.{hpp,cu}` (L0): the group's collectives.** Called by every rank with matching arguments:
- host data (eigenvalues, becsums, Hubbard occupations, force and stress terms, NMR tensors, scalars):
  sum / max / min / broadcast / gather through memory the threads share, summed in rank order, so that
  every rank gets the same bits;
- device data (densities, the NMR current, the GTO J/K/V matrices): `allreduce_sum`, `broadcast` on the
  rank's stream. Backends: NCCL (CUDA) or RCCL (ROCm), opened with dlopen at run time (`libnccl.so.2`,
  `librccl.so.1`; the build needs neither header nor library, and a missing one costs nothing), used when
  every rank has a GPU of its own; otherwise peer copies (gpuMemcpyPeerAsync, with peer access enabled
  where the devices allow it): a reduce-scatter in rank order and an all-gather. The peer path also serves
  several ranks on one GPU, which is how correctness is tested on a single card. `LOUPDFT_NCCL=0` forces
  the peer path.
- an abort flag: a rank that throws wakes the others, whose collectives then throw too (no hang), and the
  first error is reported.
With one GPU there is no Comm: every hook below is `if (comm_)`, and the one-GPU path is the code as it was.

**Plane waves, stage A: k-point parallelism (pools).** Each rank holds a full replica of the System (cell,
density grid, potential, mixer) and a contiguous slice of the irreducible k-points (all spins of each), with
the global k-weights. commit() makes the same k-list on every rank (symmetry, mesh reduction), then keeps
its slice before the basis is built. Per SCF step the ranks combine:
- the eigenvalues (gathered: occupations and Fermi level from all k-points, the same on every rank);
- the output density, tau and the LDOS (device allreduce, before symmetrisation);
- the ultrasoft / PAW becsum and the Hubbard occupations (host sums);
- the eigensolver result (max residual), H applications (sums), the wavefunction band energy;
- the step's scalars that steer the loop (broadcast from rank 0, so that every rank takes the same branch
  even where devices of different models round differently).
Everything after that (potential, mixing, PAW one-centre terms) runs redundantly on the replicated data:
cheaper than distributing a grid of a few MB, and it keeps the SCF loop's code as it is. The random start
draws the one-GPU run's random stream for each rank's own k-points (random_start skips the others), and the
eigensolvers' exit tests and search-block widths take the maximum over the group, so that a k-parallel
run follows the one-GPU run's trajectory to rounding. Forces and stress: the wavefunction terms (non-local,
Hubbard, kinetic, the becsum of the augmentation terms) are summed over the ranks; density terms are the
same on every rank. Restrictions in stage A: no k-point windows, no direct minimisation, more k-points than
ranks.

**Plane waves, stage B: bands and plane waves for large single-k cells (Gamma supercells).** Not started;
its design: wavefunction coefficients distributed by G-columns (the z-sticks of the wavefunction sphere,
as QE), distributed 3D FFTs as a slab decomposition (z-planes after the 1D z transforms, an all-to-all),
the subspace products X^H Y as local GEMMs plus an allreduce of the nb x nb blocks, the small dense
problems redundant on every rank. This touches every operator and all three eigensolvers; it is the large
item of this section and comes after stages A, C and D.

**Crystal NMR, stage C.** Each rank runs `nmr_shielding` over its own k-points (no k-point uses another's
wavefunctions: the k+q states come from a shifted solve of the same k). Nonzero shifts require only the
two transverse directions; q=0 retains all three for the f-sum and initial guesses (Pickard & Mauri,
*PRB* **63**, 245101, Eqs. 45, 52, 64–65). Time reversal uses the global k-list. Each rank computes its
finite-G Biot–Savart field locally, then sums atom tensors and susceptibility inputs with the group.
Rank zero applies the sample shape once using the global susceptibility, assembles totals and symmetrises.

**Molecular NMR, stage D: the auxiliary index P is distributed.** B = W (Q|mn) is held as column slices
B[:, P_g] per GPU, which divides its memory (the dominant array, 8 naux npair bytes) by G, as large
molecules need. Per call: J (c = B^T d: allreduce of naux; J = B c local partial, allreduce nao^2), K and
`exchange_right` (partial sums over the rank's P, allreduce of nao^2 or 3 nao^2), `giao_jk` (the
recomputed 3c integrals of the rank's aux blocks). The two steps where W mixes P (fit_W at build, and
(B Co) W in giao_jk) take a ring over the ranks: each passes its raw slice on, and every rank adds its own
columns' share. XC grid: the chunks are split by cost (n points x active AOs^2) with a fixed assignment
(the incremental modes keep per-point references), the nao^2 matrices summed. The CPHF loop stays on the
host and calls the distributed K.

### 15.2 Progress

**11 Dec 2026: stages A (k-point pools) and C (crystal NMR) in.** `System(..., gpus="0,1,...")` (or
`ngpu=n`) runs the SCF, forces, stress, `set_positions` and `nmr` over a group; one GPU keeps the old path
(no Comm object: every hook is `if (comm)`). Files: core/comm (L0 collectives, NCCL/RCCL by dlopen, peer
copies otherwise), solvers/scf (the per-step reductions), the eigensolvers' exit tests and random_start
(KSlice: the one-GPU stream), derived/forces and stress (`set_waves_only` for ranks > 0), derived/nmr
(the k sums before the finalisation; time reversal on the global k-list), api/system (rank replicas, a
thread per rank, the C API runs on the home GPU). tests/test_multi_gpu.py, 18 tests, on one card as "0,0"
and "0,0,0" (the peer path), leto, 11 Dec: all pass. Every case matches one GPU to 1e-10 Ha (energy),
1e-8 (occupied eigenvalues, occupations, forces), 1e-9 (stress) and 1e-3 ppm (shieldings, chi to 1e-9):
NC with a symmetric mesh on 3 ranks, spin + smearing, DFT+U, PAW, ultrasoft on a dual grid, Davidson,
ChefSI, r2SCAN, moves of the atoms; NMR on diamond Si (irreducible wedge, 2 and 3 ranks; full mesh with
time reversal) and quartz with ultrasoft O and with PAW. Found on the way: the empty buffer bands (zero
weight in the eigensolver) differ by up to 5e-4 Ha between one GPU and a group, as they differ under any
rounding change: they are not converged; the test holds them to 1e-3. Not yet: NCCL/RCCL on real separate
GPUs (no multi-GPU node used yet; Modal/Colab are off at 0 CU), strong-scaling numbers, the HIP compile of
the new files beyond comm.cu (gfx90a single-file check passed), stages D (GTO; held until the NMR-speed
session's GTO files are quiet) and B.

**11 Dec 2026: stage B, first step (the bands' transforms split).** With fewer k-points than GPUs (one
k-point; `gpu_split = "auto" | "k" | "bands"`) every rank holds the whole calculation and the work that
scales with the transforms is divided: `Hamiltonian::apply` and `apply_potential` run on the rank's range of
bands [nb q / G, nb (q + 1) / G) of each channel and the products are gathered in one round
(`Comm::allgather_device`: NCCL/RCCL broadcasts in a group, or peer copies between two barriers); the
density builder adds the rank's bands only and the partial densities are summed. Everything else (the
subspace algebra, orthonormalisation, the projector sums, forces and stress) runs redundantly on the same
data, so every rank takes the same path. Calls with fewer bands than ranks run whole. tests: real and
complex wavefunctions at Gamma, spin, Davidson, ChefSI, ultrasoft on the dual grid, 2 and 3 ranks: all match
one GPU (leto, 11 Dec; with the k-point and NMR tests 25 passed; single-GPU regression subset 132 passed).
The HIP build of the branch compiles for gfx90a, gfx942 and gfx1100. Next in B: the subspace products
X^H Y over plane-wave slices (local GEMM + allreduce of nb x nb) and the rotations X C over row slices,
which take over from the transforms as the cost beyond a few hundred atoms.

**11 Dec 2026: stage B, second step (Gram products `A^H B` row-split across plane waves).** In `wave_gemm`,
when `op_a == 'C'` and the contracted dimension `k` equals `npw_pad` (and `m n k batch >= 2^24`, or all calls
under `gpu_split_rows=2` for tests; `0` disables), each rank computes its plane-wave slice
`[k r / G, k (r + 1) / G)` into scratch and sums the `m x n` blocks via `Comm::allreduce_device` (extended to
`float` as well as `double`). The row split is armed on `Device` for band-split groups, paused outside
`System::on_ranks` and inside `Hamiltonian::split_bands` (where ranks hold different bands), and cleared on
`Device::release` so pooled devices never retain a dangling `Comm*`. `tests/test_multi_gpu.py` (26 passed in
21.1 s on leto, exercising `gpu_split_rows=2` across real/complex Gamma, spin, Davidson, ChefSI, ultrasoft,
plus `gpu_split_rows=0`) and the single-GPU regression subset (132 passed in 342.7 s on leto) all pass. Next
in B: the rotations `X C` (`op_a == 'N'`, `m == npw_pad`) over plane-wave row slices.

**11 Dec 2026: stage B, third step (subspace rotations `A op(B)` split across output columns).** In
`wave_gemm`, when `op_a == 'N'` and `m == npw_pad` (with `ldc == m`, `n >= G`, `m n k batch >= 2^24`, and
`k >= 256` by default — or `0` under `gpu_split_rows=2` for tests), each rank computes its contiguous
output-column slice `[n r / G, n (r + 1) / G)` directly in place into `C` (zero extra arena buffer and
zero pack/unpack kernel, unlike a packed row slice over column-major wavefunctions) and gathers the
`batch * G` contiguous segments via `Comm::allgather_device`. The `k >= 256` guard reflects the compute vs
communication ratio (`O(m n k)` vs `O(m n)` allgather). `Davidson`'s Rayleigh-Ritz GEMMs now dispatch
through `wave_gemm(dev_, false, ...)` so Davidson also gets both split Gram products and split rotations.
`ScopedTimer` phases `"wave_gemm: split gram"` and `"wave_gemm: split rotate"` (zero overhead when
`profile=0`) verify engagement in `tests/test_multi_gpu.py`. Verified on leto (27/27 `test_multi_gpu.py`
in 17.9 s; 277 passed, 2 skipped in 531.9 s across the single-GPU solver/operator/forces/NMR regression
subset) and full HIP fat-library build (`gfx90a,gfx942,gfx1100`, zero errors).

**11 Dec 2026 (17:46 CET): Modal 4×A100-SXM4-80GB run postmortem and bundle fixes (`ap-UZdOWqupTJ3sfD1mI0yAyf`, $9.12).**
The first multi-GPU Modal run (`exit: 124`, 2700 s timeout) failed in <4 s across all 25 NCCL tests, 5 peer
tests, and 9 `mgpu_bench.py` runs (`si64_k`, `quartz_nmr`, `si216_gamma` on 1/2/4 GPUs) from three causes,
leaving no valid multi-GPU scaling numbers:
1. `lib/sm_80/libloupdft.so` built on WSL (Ubuntu 24.04, GCC 13 / glibc 2.39) required `GLIBCXX_3.4.31` and
   `GLIBC_2.38` (`__isoc23_{sscanf,strtol,strtoll,strtoul}`, plus `arc4random@GLIBC_2.36`), missing in the
   Modal Debian container; fixed in `tools/modal_mgpu_pack.sh` by linking static hidden `libstdc++`/`libgcc`
   (`-static-libstdc++ -static-libgcc -Wl,--exclude-libs,ALL`) plus `libglibc_compat.a` `--wrap` shims to
   `GLIBC_2.2.5`/`getrandom@GLIBC_2.25` and an upfront `readelf -V` check (`<= GLIBC_2.35`, zero `GLIBCXX_`).
2. `tests/test_nmr.py` (`from tests import util`) and `quartz_nmr` (`from tests import test_nmr`) were
   shadowed by `/usr/local/lib/python3.10/site-packages/tests/__init__.py` (PEP 420 regular package beats
   namespace directory); fixed in `tools/modal_mgpu_job.sh` by creating `$PWD/tests/__init__.py` in the
   unpacked bundle, prepending `$PWD` to `sys.path`, and adding an upfront `.so` + `tests.util` smoke check.
3. An unkilled background `nvidia-smi` loop in `tools/modal_mgpu_job.sh` held the runner pipe open for 45 min
   after the errors; fixed with `</dev/null >/dev/null 2>&1` and an `EXIT` `trap` killing `$MON_PID`.
Awaiting owner approval before any Modal rerun.

**11 Dec 2026 (18:30 CET): Modal 4×A100-SXM4-80GB run 2 (`ap-p6CNRuTe5ZGHiC7o6zZ3AY`, `exit: 0`, 53.2 s GPU wall, $3.79 estimate).**
The `glibc<=2.35`/static-`libstdc++` `.so` (`sm_80`) loaded cleanly and the monitor-loop fix exited
immediately. `tools/mgpu_bench.py` completed all 9 runs across 1/2/4 GPUs (backend not logged):
- `si64_k` (64-atom Si, 10 k-points, 10 SCF iters, `E = -252.23785529596` Ha):
  `1 GPU`: `t_scf 6.830 s` (`t_total 7.893 s`); `2 GPUs`: `6.283 s` (`7.335 s`); `4 GPUs`: `4.997 s` (`6.273 s`, 1.37x SCF).
- `quartz_nmr` (9-atom quartz, 64 k-points, 13 SCF iters + GIPAW NMR, `sigma_iso` within ~2e-4 ppm):
  `1 GPU`: `t_scf 1.008 s`, `t_nmr 4.462 s` (`t_total 5.663 s`);
  `2 GPUs`: `t_scf 1.132 s`, `t_nmr 2.536 s` (`1.76x` NMR, `t_total 3.868 s`);
  `4 GPUs`: `t_scf 1.073 s`, `t_nmr 1.639 s` (`2.72x` NMR, `t_total 3.028 s`).
- `si216_gamma` (216-atom Si, Gamma, 11 SCF iters, stage B band+row+col split, `E = -851.1823836822` Ha):
  `1 GPU`: `t_scf 5.141 s` (`t_total 5.419 s`); `2 GPUs`: `3.662 s` (`1.40x`, `t_total 4.402 s`);
  `4 GPUs`: `3.017 s` (`1.70x`, `t_total 3.624 s`).
- `tests/test_multi_gpu.py` (NCCL & peer) hit a collection error (`ModuleNotFoundError: No module named 'test_paw'`)
  because creating `tests/__init__.py` turned `tests/` into a package so bare `import test_paw` also needs
  `$PWD/tests` on `sys.path`; fixed in `tools/modal_mgpu_job.sh` (`sys.path[:0] = ['$PWD', '$PWD/tests']`,
  verified locally against a dummy `site-packages/tests/__init__.py`).

**11 Dec 2026, `mgpu-opt` (through `8e4cfcf7d4`): stages A–D, single-card verification and scaling protocol.**
- The previous run 2 logs show four A100s active and nine converged plane-wave/crystal records. Those
  historical times do not isolate cold setup, prove NCCL engagement or cover Stage D. Run 3 stopped
  before results were downloaded: only the application-creation log, no output directory or ledger row.
  The local December profile ledger shows run 1 metered-after $9.1201, run 2 $8.3401 before/after with
  $3.7914 **estimated**, not settled. The empty in-flight file is not a bill. Remaining credit under
  the $30 cap is unknown; obtain current metering and account for run 3 before authorizing any new run.
- Multi-rank GTO distributes fitted columns round-robin and raw auxiliary shells by Cartesian count.
  J sums packed partial J, not a second copy of the global density. K, cached right factors, GIAO,
  XC (including incremental updates) and COSX share the partitioned work. The metric and eigensolve
  remain on rank zero. Budgets use selected-device free memory per colocated rank, complete shells,
  right-factor storage and bounded GIAO panel staging. A single explicit ordinal uses the original
  single-rank engine. `None` consults `LOUPDFT_GTO_GPUS`, integer counts name GPUs starting at zero;
  strings and lists name ordinals. An empty list selects the current device without reading the environment.
  A distributed GTO fit cannot use local, range-separated or compressed DF, localized exchange, RPA or
  host/direct placement. Grid XC supports all ten kinds; XC derivatives require LDA or PBE. Analytic nuclear
  gradients require single-GPU dense DF, not COSX exchange or a residual hook. `NativeCalculator` defaults
  to the current device. TenXC can split response nodes separately (§15.3); its fits require stored dense B.
- On trillian RTX A4000 (`sm_86`), **one physical GPU**: 87 passed across both multi-GPU files,
  `test_gto_integrals.py` and targeted gradient, local-fit, COSX, NMR, solver and exchange callers.
  This includes failed strict NCCL setup on duplicate ordinals, followed by a fresh DF J calculation
  matching single rank. A separate two-rank peer check exhausted each rank's arena in turn between
  two reductions. Both runs propagated the originating error and a fresh group summed to 3 then 6.
  `make layers`, CUDA `sm_120`, HIP `gfx90a,gfx942,gfx1100` and `ldd -r` passed.
  No ROCm runtime, distinct-card placement, vendor all-gather or real scaling validation.
- Each system owns its communicators exclusively until teardown (idle reuse: §15.15). All ranks rendezvous
  before a single issuer submits all streams together and checks vendor status; a rank exception
  before submission wakes peers instead of stranding an unmatched operation. This is **not** fault
  tolerance: blocking InitAll, grouped launch, teardown or later stream waits can still stall on a
  driver, network or hardware fault. No live abort from another rank; no such vendor fault reproduced.
  See NVIDIA [group calls](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/groups.html)
  and [fault tolerance](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html#fault-tolerance).
- Repack from the integrated revision with `tools/modal_mgpu_pack.sh`; earlier branch bundles lack the
  integrated Gaussian APIs. Historical branch-only `~/build/mgpu_bundle_8e4cfcf7d4.tar.gz` includes
  `sm_80` and `sm_90`, passed ELF version, relocation and import checks, and loaded both peptide
  inputs (1064/2064 AOs). Unpacked on trillian, `tools/modal_mgpu_job.sh --collect-only` collected
  48 tests and a 12-test peer subset. Missing test file: exit 4 with log. On `sm_86`, asking for a
  second GPU after one-card `si_smoke` exited 1, retaining cold and warm −7.7819510181468585 Ha plus
  the failed two-GPU attempt. A 20 ms deadline on the same path exited 1 with only `started` and
  `failed` (`TimeoutExpired`); invalid CLI exited 2 without altering the previous symlink or target.
  The launcher requires three distinct devices for its tests, requires NCCL for the primary CUDA run,
  and retains per-stage logs. Each benchmark case/count starts in a new process and repeats from scratch
  there (cold/warm, including one GPU); records report actual backend and per-rank ownership.
  Defaults: `--timeout 600` per pair, `--total-timeout 1800` for all pairs (seconds). Atomic
  checkpoints survive later case failures **in the output directory**; external cancellation before
  download can still lose the directory. No new cloud execution.
- **RI-dRPA decomposition experiment**, `tools/mgpu_rpa_trial.{cu,py}` only, not a production TenXC
  route. PySCF RHF water/6-31G, Weigend RI (71 auxiliaries, 40 transitions), 50 frequency nodes.
  Independent adaptive direct integral in transition space: `-0.13793652404475837` Ha. FP64 GPU
  GEMM + Cholesky on 1/2/3 ranks on that same card agreed within `6.63e-13` Ha for both methods.
  A: frequencies 25/25 or 16/17/17, full B 22,720 bytes and 23,040 B+gap upload bytes per rank,
  one 8-byte host energy input per rank. B: transitions 20/20 or 13/13/14, B 11,360 each or
  7,384/7,384/7,952 bytes; total B+gap upload 23,040 bytes. Each rank submitted 2,016,400 bytes
  over 50 device all-reduces of partial Π **before** rank-zero Cholesky/logdet. Peak trial arena
  increment at three ranks: A 168,452 bytes each; B 137,476/55,432/56,968 bytes (excludes external
  peer scratch). Counts are application payload, not physical link traffic. A avoids per-frequency
  synchronization if B fits; B saves tensor storage but replicates Π, communicates O(nω naux²) and
  serializes factorization. The trial also compiled for the three HIP targets; no real-card scaling
  or FP32 accuracy claim.

### 15.3 Current single-card evidence and TenXC response use

- **Crystal NMR** (`db370e3` against `5b3c193`): one susceptibility download per chunk instead of 18.
  For nine-atom quartz on a 45³ grid the changed field payload per rank falls from 6,561,000 to 648 bytes
  (nine doubles per atom rather than per FFT point; excludes unchanged terms, not measured link traffic).
  On leeloo, one RTX 4000 Ada, six k-points, 25 Ha, q=0.01: warmed NMR wall time excluding SCF fell
  10.0–10.6%, 11.2–11.8% and 7.7–9.6% at fixed counts of one, two and three colocated ranks respectively.
  Ranges span ABBA/BAAB orders, **not** GPU scaling. Across the measured NC and ultrasoft probes the largest
  absolute differences were 1.31147×10⁻⁴ ppm for total shielding and 1.64681×10⁻¹² for χ_pGv.
  Evidence: `/mnt/homes/zwingel/loupdft/nmr-scale-5b3c193/`.
- **TenXC**: [response placement and limits](plans/tenxc-v3.md#14-response-placement-and-cost).
  `python tools/mgpu_bench.py run.json --gpus 1 --cases tenxc_smoke` runs screened water/def2-SVP cold
  and warm. `ala4_tenxc` uses def2-TZVP; neither is in the default list. `--gpus 1,2` requests distinct
  cards for the second count. An unavailable device fails that count and leaves earlier records intact.
  No distinct-card or ROCm execution evidence for these changes. The earlier `a9a30f0` offline bundle
  predates this API; use a matching library and Python tree.

### 15.4 Same-node strong scaling (12 Dec 2026)

Four distinct A100-SXM4-40GB cards, CUDA sm_80, NCCL 2.30.7 installed; the rank layout confirmed
NCCL use. SCF seconds, excluding system setup. `tools/mgpu_bench.py` inputs, 15 Ha, energy and
density tolerances 1e-9 and 1e-7. The two- and four-card columns are medians of four runs per build
in one process, ABBA then BAAB with the build order reversed (A = `16b1ba4`, B = this change).
The one-card B reference is a single run, not an estimate of a change to one-card performance.

| Case | 1 GPU B | 2 GPUs A | 2 GPUs B | 4 GPUs A | 4 GPUs B | B, 1 → 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Si216 Γ | 5.132 | 3.635 | 3.647 | 2.788 | 2.735 | 1.88× |
| Si64, 10 irreducible k-points | 6.470 | 5.242 | 5.233 | 3.843 | 3.849 | 1.68× |

The four-card Γ median fell 1.9%, but the order means fell 8.3% and 0.2% respectively;
the first A call was slow. The two-card Γ and both k-point comparisons are within 0.4%.
No general SCF speedup established. Si216 took 11 steps on one GPU and 12 on several in
both builds; Si64 took 10 throughout. The four-card Γ profile recorded 43 intermediate
rotations without a gather. Dense eigensolves still took 0.697 s of 2.733 s in that profile.

Quartz, 64 k-points, 25 Ha, q=0.01: one run per count, NMR alone 3.722 / 2.164 / 1.433 s on
1 / 2 / 4 GPUs (2.60×); whole calculation 4.846 / 3.637 / 2.749 s. Across the three cases
the largest deviation from one GPU was 3.06e-11 Ha; quartz isotropic shielding differed by
at most 0.000300 ppm. `tests/test_multi_gpu{,_gto}.py`: 55 passed with NCCL, 19 selected
tests passed with forced peer copies on distinct GPUs, all 55 passed with colocated peer
ranks. These include molecular DF, COSX and NMR parity, not a molecular speed claim.
HIP compile checks covered gfx90a, gfx942 and gfx1100; no AMD or eight-GPU runtime result.

### 15.5 NMR response scaling (12 Dec 2026)

A single k-point now uses the replicated wavefunctions of the band-split SCF. At Γ the
real half-sphere coefficients expand once, with the SCF's screened couplings for US/PAW.
The zero-shift velocity and L_R Q_R solves divide independent columns; the velocity corrections
are gathered once per refinement, not per CG step. Each shifted eigensolve and its transverse
response stay on one rank. With time reversal there are only three such tasks. The unperturbed
terms enter the answer once. For several k-points, the split stays over k. In molecular NMR
antisymmetric CPHF and GIAO matrices use n(n−1)/2 entries per field in the reduction rather
than n²; this is a payload count, not a molecular runtime measurement.

Four distinct A100-SXM4-40GB cards, CUDA, NCCL 2.30.7. Response wall seconds, **not SCF**.
Nine-atom quartz with 64 k-points, 25 Ha, q=0.01, against `e3447ca` on the same allocation:
ABBA then BAAB, reversed build order, four samples per side per row. SCF tolerances 1e-10
and 1e-8. Each repeat reuses the same SCF state.

| 4 GPUs | Old median | New median | Change in mean, ABBA / BAAB |
| --- | ---: | ---: | ---: |
| First response | 1.544 | 1.439 | −6.8% / −6.7% |
| Repeat response | 1.485 | 1.409 | −4.9% / −5.0% |

First response, new build, one sample each on 1 / 2 cards: 3.572 / 2.140 s (1→4: 2.48×).
At Γ the old multi-GPU path rejected the request. New path, medians of two repeats per count:

| Quartz, Γ | 1 GPU | 2 GPUs | 3 GPUs | 4 GPUs |
| --- | ---: | ---: | ---: | ---: |
| 9 atoms, 25 Ha | 0.339 | 0.298 | 0.249 | 0.254 |
| 27 atoms, 1×1×3 cell, 20 Ha, 84 bands | 0.771 | 0.580 | 0.367 | 0.384 |

The 27-atom three-card run split 216 zero-shift columns 72/72/72 and ran one shift per card.
Across 43 calls, compared with one card at the **same** sampling, max |ΔE| 1.85e-11 Ha,
|Δσ_iso| 0.000297 ppm, |Δσ_tensor| 0.000452 ppm, CG residual 6.04e-8 and eigenstate residual
9.49e-9. Γ sampling is not a substitute for k-point convergence. Distinct-card tests: 11 NCCL,
7 forced peer, including US/PAW and molecular response; local queued GPU: 70 tests passed,
including the QE-GIPAW references. No timings on the local card. The A100 figures are for
`d84c112` before the host table change below.

**Host setup, measured separately.** All ranks now share one reconstruction for the system's
species (Pickard & Mauri, PRB 63, 245101 (2001); Yates, Pickard & Mauri, PRB 76, 024401
(2007)). One angular block supplies all magnetic quantum numbers and one Bessel evaluation
supplies all radial channels of a given angular momentum. Only the last reconstruction is
kept. `table_cache=0` rebuilds it per call. No extra device storage is kept between calls.

CPU only, Si and O NC GIPAW files, 25 Ha, q=0.01, same-process ABBA/BAAB, four samples per
side. Median time **building** the host tables, not a cache hit: 50.47→20.78 ms with one
thread, 22.95→5.79 ms with four. Bitwise equality at both thread counts for the reconstruction
and radial tables (smooth/step/single, two ranges and radius ratios) and all angular blocks
through l=3. Not an additional measured GPU speedup.

### 15.6. Single-k shifted eigenproblems (12 Dec 2026)

For the GIPAW response (Pickard & Mauri, PRB 63, 245101, 2001; Yates et al.,
PRB 76, 024401, 2007), the zero-shift solution already gives a first-order
approximation to the occupied subspace at k+q. In the Ritz basis the projected
Newton equation separates by occupied column (Edelman, Arias & Smith, SIAM J.
Matrix Anal. Appl. 20, 303, 1998). Use mixed-precision corrections with the
appropriate overlap, require the requested residual on a fresh double-precision
Hamiltonian application, and use LOBPCG if the warm start is unavailable or
the correction fails. The zero-shift response enters the susceptibility with
a factor proportional to 1/q². Tightening that solve reduced the 10 Ha quartz
three-rank vs one-rank maximum tensor difference from 0.00144 to 0.00041 ppm.

Four A100-SXM4-40GB, NCCL, Γ quartz repeated three times along c (27 atoms,
20 Ha, 84 bands, q=0.01, SCF 1e-10/1e-8, eig 1e-8, CG 1e-7). Same binary,
ABCCBA then CBAABC, fresh System and cache per letter. Medians in ms over
four calls per column and method. Wall time is `s.nmr()` only, excluding SCF;
the eig column is the native stage on the longest response rank, not GPU-summed.

| `nmr_eig` | First | Repeat | Repeat eig | First correction columns by rank |
|---|---:|---:|---:|---|
| A: 0 LOBPCG | 321.7 | 219.1 | 112.8 | — |
| B: 1 shift owner (default) | 220.6 | 131.8 | 24.6 | 0/72/72/72 |
| C: 2 shared | 252.3 | 145.5 | 30.0 | 54/54/54/54 |

B beat A by 1.74× and 1.64× on repeats in the two orders. C also beat A but
lost to B in both repeat orders. It shares a single Ritz basis per shift and
returns the corrected columns; the transfers and smaller local solves did not
pay here. B repeat wall at 1/2/3/4 GPUs: 345.8/230.9/140.4/131.8 ms (two
repeats each at 1–3 GPUs). At 9 atoms, 25 Ha, three GPUs took 44.4 ms vs 46.7
on four. Do not extrapolate these to a k-mesh or to the full SCF workflow.

Across 46 calls vs one-card LOBPCG on the corresponding structure, max
|Δiso| 0.000081 ppm, |Δtotal| 0.000195 ppm, SCF energy difference <1.3e-11 Ha,
eigen residual <8.35e-9 and CG residual <6.21e-8. Full tensor and individual
terms checked, including independent NC, ultrasoft and PAW tests on four GPUs.

### 15.7. Projected conjugate gradients and the Γ velocity (12 Dec 2026)

**Accuracy change.** For the GIPAW velocity (Pickard & Mauri, PRB 63, 245101;
Yates, Pickard & Mauri, PRB 76, 024401), the p projector vanishes at zero
momentum but its Cartesian derivative does not. Omitting it introduced a jump
between the unshifted and shifted response equations. On nine-atom Γ quartz
(25 Ha, CG tolerance 1e-10), reducing q from 0.01 to 0.001 Bohr⁻¹ moved the
xx shape contribution from −135.56 to −14952.03 ppm before the fix, versus
14.118 to 14.125 ppm after. Recompute affected Γ results; matching the old
solver across GPU counts did not detect this error. The dense reference now
checks Γ as well as an off-centre k-point with central-difference velocities.
At q < 0.005 the shifted current uses double precision to avoid amplifying
FFT roundoff. Check convergence in both SCF and eigensolver tolerances when
reducing q; rank agreement alone is not an accuracy estimate.

**Comparison.** Both sides use the corrected velocity (`ab9f261be9`). The new
solver uses a positive shifted kinetic preconditioner, applies the nonlocal
part of H − εS in one projector pass and distributes the unshifted double
residuals by column. Final residual tolerances are not relaxed. Same 27-atom
Γ quartz as §15.6, `nmr_eig=1`, 20 Ha, 84 bands, q=0.01, SCF 1e-10/1e-8,
eig 1e-8, CG 1e-7. Same process, ABBA then BAAB, fresh system and SCF per
letter. Median `s.nmr()` time in ms, excluding SCF. Four first calls per side;
eight repeat calls per side on four A100-SXM4-40GB GPUs, 16 on one RTX 4000 Ada.

| GPUs | Solver | First call | Repeat | Repeat CG | Max CG iterations |
|---|---|---:|---:|---:|---:|
| 4 A100 | Previous | 299.1 | 133.4 | 78.6 | 34 |
| 4 A100 | New | 245.3 | 94.9 | 45.7 | 17 |
| 1 RTX 4000 Ada | Previous | 977.4 | 924.7 | 507.9 | 34 |
| 1 RTX 4000 Ada | New | 780.5 | 724.3 | 339.7 | 17 |

Four-GPU repeat CG speedups were 1.75× and 1.72× in the two orders. The new
response took 232.7 / 153.0 / 95.1 / 94.9 ms on 1 / 2 / 3 / 4 A100s (two
repeats at 1–3 GPUs). Three GPUs cover all three shifted directions. A fourth
shared the 216 unshifted columns equally but did not meaningfully reduce wall
time. These are response timings, not an SCF or general k-mesh scaling result.

Across 53 A100 calls including nine-atom NC, ultrasoft and PAW quartz, maximum
|Δiso| 0.000116 ppm, |Δtotal| 0.000292 ppm, |ΔE| < 1.3e-11 Ha. References:
previous solver on one GPU for 27 atoms and four for nine atoms, tightened
to 1e-10 for ultrasoft and PAW. The full tensors, individual terms and
residuals were checked. The GPU tests also cover q=0.001 and independent
LOBPCG comparisons.

### 15.8. Shifted Sternheimer response (12 Dec 2026)

On the §15.7 Γ quartz case, all 144 transverse columns needed the first
eight steps, but only four or five needed the last. The shifted solve can
now finish on the occupied-block FFT batch once the other half meets the
same residual tolerance. Keeping the local part of the unshifted Hamiltonian
image avoids subtracting the old projectors for each shift. For 9,824 padded
plane waves this also removes two 144-column complex-double scratch blocks
(43.2 MiB per shifted solve, not a measured reduction in peak GPU memory).

Matched A100-SXM4-40GB allocation against `3f7898ac27`, same inputs and
tolerances as §15.7. Median repeat times in ms. Shifted CG is the longest
sum of nonzero-shift solve times on any rank, measured separately from q=0
on both builds. Response is `s.nmr()` wall time, excluding SCF.

| GPUs | Shifted CG before | After | Response before | After |
|---|---:|---:|---:|---:|
| 3 | 22.34 | 19.69 | 89.40 | 86.67 |
| 4 | 21.94 | 19.81 | 87.16 | 85.21 |

Four GPUs: ABBA then BAAB, four repeats per fresh system, shifted time down
11.5% and 9.6% respectively. Three GPUs: BAAB, three repeats per system.
The unshifted solve alone took 19.6 ms on four GPUs. The fourth GPU does
not add another independent shift. First-call times varied: 226.7→208.7 ms
on four and 216.6→221.2 ms on three. No general first-call speedup claimed.

Across 82 calls including nine-atom NC, ultrasoft and PAW quartz, maximum
|Δtotal| 0.000231 ppm and |Δiso| 0.000121 ppm against the previous solver
(one GPU for 27 atoms, four for nine). An independent double-precision
recalculation of the 27-atom shifted residuals after the mixed corrections
gave a maximum norm of 4.58e-8 for a 1e-7 target.

### 15.9. Molecular GIAO shielding, including setup and SCF (12 Dec 2026)

Native PBE0/pcSseg-2, def2-universal-jkfit, dense DF exchange, grid 0→3,
SCF 1e-10 Ha and 1e-7 commutator, CPHF 1e-7. Seconds from constructing
`NativeRKS` with a parsed molecule through `kernel()`, `giao_shielding()`
and isotropic averages. Includes grid, fit and communicator setup each time;
excludes imports, basis parsing and teardown. No reuse of an SCF solution.

| Molecule | 1 GPU | 2 GPUs | 4 GPUs | 4 GPUs before (`314c55dccb`) |
|---|---:|---:|---:|---:|
| Alanine, 13 atoms, 314 AOs | 1.464 | 1.088 | 1.123 | 1.502 |
| Ala4, 43 atoms, 1064 AOs | 22.193 | 14.998 | 14.231 | 20.232 |

One A100-SXM4-40GB node, NCCL on distinct cards, 8 CPU cores (5 OpenMP
threads, 2 OpenBLAS), PySCF 2.15.1. Four-card medians over four fresh
systems per build in the same process, ABBA then BAAB, after water warmup.
Ala4 wall time fell 32.2% and 28.7% in the two orders; alanine 25.6% and
27.2%. One and two cards are single observations. On Ala4 the two-card
baseline was 20.425 s. For the new build two cards used about half the
GPU-seconds of four. The 1→4 ratio includes host optimizations in the
distributed path, not just the benefit of adding cards.

Ala4 on four cards: setup plus SCF fell 8.29→5.78 s, response 11.94→8.45 s.
All runs took 18 SCF cycles and 8 CPHF steps. The remaining 6.29 s in
`assemble` includes waiting for the overlapping CPU nuclear integrals.
Grid time in the distributed breakdown counts only time not overlapped
with density fitting. Across both molecules the new multi-GPU results
differed from one GPU by at most 1.78e-11 Ha, 0.000046 ppm isotropic and
0.000268 ppm per shielding component. These are parallel consistency
checks, not errors against experiment.

Reproduce Ala4 with `python tools/mgpu_bench.py run.json --gpus 1,2,4 --cases ala4_df`
(the standalone tool reports a cold and a warm run in one process per count).

### 15.10. Molecular GIAO with GPU nuclear integrals (12 Dec 2026)

Native shielding now evaluates and contracts the diamagnetic and paramagnetic
integrals together in FP64 after CPHF. Each card owns a range of nuclei and
returns two 3 × 3 tensors per nucleus. No per-nucleus AO matrix is retained.
For Ala4 this removes a 1.17 GB host cache of paramagnetic operators alone.
The field-only one-electron integrals, including the ECP correction, still
use libcint. References: Ditchfield, Mol. Phys. 27, 789 (1974); Dupuis,
Rys and King, J. Chem. Phys. 65, 111 (1976).

Same protocol as §15.9. Seconds from native setup through isotropic shieldings
on one A100-SXM4-40GB node. The four-card comparison remeasured `62272140bf`
on that node, not against the earlier table. Medians of four runs per build,
ABBA and BAAB. One- and two-card times are single observations.

| Molecule | 1 GPU | 2 GPUs | 4 GPUs | 4 GPUs before |
|---|---:|---:|---:|---:|
| Alanine, 314 AOs | 1.297 | 0.995 | 0.979 | 1.103 |
| Ala4, 1064 AOs | 15.199 | 10.031 | 7.676 | 13.543 |

Ala4 four-card wall time fell 43.7% in each order. The response alone
fell from 7.988 to 2.126 s, with `assemble` down from 5.838 to 0.0184 s.
The old timer included waiting for CPU integrals launched earlier, so this
is a change in exposed time, not an isolated kernel speedup. Setup and SCF
now take 5.56 s, about 72% of the total. For Ala4, four cards versus one
gave 2.52× for the response and 1.98× end to end.

With four cards the two builds agreed to 1.14e-11 ppm per tensor component
across both molecules; energies and iteration counts were unchanged.
With the new build, the largest changes versus one GPU were 1.78e-11 Ha,
0.000046 ppm isotropic and 0.000268 ppm per component. The separate
diamagnetic and paramagnetic checks against libcint include translated
centres, Cartesian and spherical functions through h, and a finite Gaussian
probe. These compare implementations, not accuracy against experiment.

### 15.11. Molecular GIAO: distributed setup and SCF (12 Dec 2026)

Same protocol and convergence criteria as §15.9, on one A100-SXM4-80GB
node. The previous build (`adb74eecf4`) was remeasured on the same cards.
Four-card figures are medians over four fresh runs per build, ABBA then
BAAB. One and two cards are single observations. Seconds through isotropic
shieldings, including grid, density fit and communicator setup:

| Molecule | 1 GPU | 2 GPUs | 4 GPUs | 4 GPUs before |
|---|---:|---:|---:|---:|
| Alanine, 314 AOs | 1.172 | 0.829 | 0.896 | 0.977 |
| Ala4, 1064 AOs | 15.699 | 7.417 | 5.331 | 7.025 |

For Ala4 on four cards, setup plus SCF fell from 5.036 to 3.405 s
(32.4%). The separate stage medians were 1.599→1.281 s for setup,
3.437→2.131 s for SCF and 1.989→1.919 s for response. Stage medians
need not sum to the median total. Host integrals and the initial density
now overlap fitting on a fresh calculation; these timings count only
exposed work. The complete calculation took 25.0% and 21.8% less time
in the two orders. The 2.95× gain over one card includes this overlap
and SCF optimizations, not just division of the same work across cards.
Two cards used fewer GPU-seconds. On alanine four-card setup increased
from 0.456 to 0.492 s, but SCF fell from 0.406 to 0.281 s.

The grid preserves PySCF's point order, ownership and padding. Keep the
same triangular solve for the auxiliary metric at every GPU count. An
alternative combining unsorted points with direct triangular inversion
missed the two-card Ala4 energy tolerance (1.18e-10 Ha). The accepted
path shares the transformed occupied-orbital update between both exchange
terms, reduces them together and evaluates the large SCF commutator on
rank zero. No change to the precision switches or stopping criteria.

All runs took 16 SCF cycles for alanine or 18 for Ala4 and eight CPHF
iterations. Maximum differences versus one card: 6.83e-12 Ha, 0.000036 ppm
isotropic and 0.000426 ppm per tensor component. At four cards, maximum
change from the previous build was 3.64e-12 Ha and 0.000065 ppm per
component. These bounds apply to the stated PBE0 protocol, not arbitrary
auxiliary fits. In a separate alanine PBE grid-1 check forcing spectral
fitting (`LOUPDFT_GTO_CHOLESKY_W=0`), one versus two peer ranks differed
by 9.87e-10 Ha (previous build 9.85e-10 Ha).

### 15.12. Molecular GIAO: resident multi-GPU SCF (12 Dec 2026)

Same PBE0 protocol as §15.9. One A100-SXM4-40GB node, distinct GPUs
with NCCL. The four-card comparison remeasured `c9ef150d36` in the same
process (ABBA, BAAB; medians of four fresh calculations per build).
One- and two-card times are single observations. Seconds through isotropic
shieldings, including setup:

| Molecule | 1 GPU | 2 GPUs | 4 GPUs | 4 GPUs before |
|---|---:|---:|---:|---:|
| Alanine, 314 AOs | 1.432 | 0.856 | 1.461 | 1.958 |
| Ala4, 1064 AOs | 17.472 | 7.608 | 6.140 | 7.685 |

Ala4 four-card SCF fell from 3.127 to 1.449 s (2.16×); both orders
saved over 54% of SCF time. End-to-end time fell 20.1% (23.1% and 15.7%
in the two orders). Setup took 2.287 s and response 2.395 s after the
change, now both larger than SCF. Stage medians do not add exactly.
The 2.85× one-to-four ratio includes changing the SCF algorithm, not just
adding cards. The previous node in §15.11 had substantially faster setup:
compare builds on the same node. Alanine four-card SCF fell from 0.460 to
0.245 s, but setup variability dominated (total savings 20.6% and 0.5%
in the two orders).

The first GPU holds the SCF matrices, Pulay history and orbital solver.
The ranks share J, K and grid integration. Only scalar convergence data
and solver status return each cycle. Host work still includes the initial
guess, setup, grid changes (including the COSX projection if selected)
and collecting the final orbitals. This does not make the GIAO response
device-resident. The extra SCF workspace is released before response.
At this point single-GPU calculations and Python density hooks retained
the host loop. See §15.14 for the current single-GPU default.

Every alanine run took 16 SCF cycles, every Ala4 run 18, both with eight
CPHF iterations. Grid/precision switches stayed at cycles 5/10 and 6/12.
Maximum differences versus one card: 1.46e-11 Ha, 0.000039 ppm isotropic
and 0.000288 ppm per tensor component. At four cards the maximum change
versus the previous build was 6.83e-12 Ha and 0.000046 ppm per component.

### 15.13. Molecular GIAO: single-card SCF and three-field response (12 Dec 2026)

PBE0/pcSseg-2, §15.9 protocol, one A100-SXM4-80GB node with NCCL on
distinct cards. Seconds through isotropic shieldings, including setup.
Before = `03130841ab`, remeasured on this node. Before/after on one and
four cards are same-process ABBA then BAAB, medians of four fresh solves
per build after water warmup. The one-card default and two-card columns
are single observations.

| Molecule | 1 before | 1 default | 1 resident | 2 GPUs | 4 before | 4 GPUs |
|---|---:|---:|---:|---:|---:|---:|
| Alanine, 314 AOs | 1.384 | 1.044 | 0.769 | 0.893 | 1.137 | 1.087 |
| Ala4, 1064 AOs | 14.763 | 12.757 | 8.711 | 5.850 | 5.898 | 4.681 |

The resident column used `LOUPDFT_GTO_RESIDENT_SCF=1` on one GPU.
The default at that revision kept SCF and response iterations on the host on one card. Both
paths overlap one-electron field integrals with GPU derivatives; `int1e`
in the response breakdown counts exposed time only. Large single-card
calculations also overlap grid and initial-guess work with setup.
The GPU CPHF solver keeps the three search directions and residuals on
the first GPU, sharing exchange across ranks for both DF and COSX.
It still checks scalar convergence on the host. A verbose response,
a truncated or reordered occupied/virtual basis, or a fit that is not
dense and in core uses the host solver. `LOUPDFT_GTO_GPU_CPHF=0` selects
that solver explicitly. Neither option changes convergence thresholds.

Ala4 elapsed time fell 41.0% on one GPU with resident SCF (44.7% and
40.8% by order) and 20.6% on four (16.7% and 20.9%). Stage medians:

| GPUs | Setup before → after | SCF before → after | Response before → after | CPHF within response |
|---|---:|---:|---:|---:|
| 1 resident | 2.947 → 1.670 | 6.591 → 3.075 | 5.351 → 3.962 | 2.420 → 1.366 |
| 4 | 1.901 → 1.811 | 1.353 → 1.344 | 2.636 → 1.523 | 1.101 → 0.468 |

Stage medians need not sum to elapsed time. Four GPUs were 1.86× faster
than one resident GPU on Ala4, but used more GPU-seconds. Setup alone
took 1.81 s on four GPUs; the GIAO J/K derivative took 0.76 s of the
remaining response. For alanine, setup dominated the four-card run.

All runs kept the same SCF/CPHF counts (16/8 and 18/8) and grid/precision
switches (5/10 and 6/12). The one-card default matched the previous
energy, isotropic shieldings and total, diamagnetic and paramagnetic tensors
bit for bit on both molecules. Across all pairs of builds and card counts,
maximum differences were 1.41e-11 Ha, 0.000040 ppm isotropic and 0.000311
ppm per total tensor component. These measure numerical agreement, not
accuracy against experiment.

### 15.14. Molecular GIAO: resident default, setup and magnetic three-centre integrals (12 Dec 2026)

In-core dense fits now default to resident SCF on one GPU as well as on
multiple GPUs. Eligible hybrid responses use GPU CPHF. To request both
host loops set `LOUPDFT_GTO_RESIDENT_SCF=0` and `LOUPDFT_GTO_GPU_CPHF=0`.
A Python density hook, local exchange or host diagonalisation still requires
the host SCF loop. Neither convergence thresholds nor screening cuts changed.

PBE0/pcSseg-2, §15.9 protocol on one A100-SXM4-80GB node. Before =
`003fe5f784` **with resident SCF and GPU CPHF already enabled**. After =
the new defaults. Both paths checked at runtime. Medians in seconds for
four fresh solves per build on one and four cards, ABBA then BAAB in one
process. Two cards: one observation. NCCL on distinct cards.

| Molecule | 1 before | 1 after | 2 after | 4 before | 4 after |
|---|---:|---:|---:|---:|---:|
| Alanine, 314 AOs | 0.665 | 0.577 | 0.783 | 0.880 | 0.930 |
| Ala4, 1064 AOs | 8.632 | 7.587 | 5.032 | 4.031 | 3.517 |

Ala4 elapsed time fell 12.1% on one GPU (13.5%, 11.9% by order) and
12.8% on four (12.8%, 13.2%). Four GPUs gave 2.16× the throughput of
one for the full calculation and 3.10× for response alone. On alanine
the four-card median was 5.7% slower than before: setup varied enough
to outweigh faster response. Prefer one GPU for that size.

| Ala4 GPUs | Setup before → after | SCF before → after | Response before → after | Magnetic J/K within response |
|---|---:|---:|---:|---:|
| 1 | 1.582 → 1.270 | 3.098 → 3.079 | 3.943 → 3.238 | 2.258 → 1.570 |
| 4 | 1.450 → 1.156 | 1.268 → 1.286 | 1.314 → 1.045 | 0.705 → 0.450 |

Stage medians need not sum to elapsed time. Setup includes the initial
grid and fit. The fine grid can now finish during coarse-grid SCF; any
wait at the switch counts towards SCF. Combined setup and SCF dropped
4.684 → 4.353 s on one card and 2.718 → 2.470 s on four.

Magnetic J/K includes the three-centre integrals, spherical transforms
and contractions. A separate synchronised alanine profile on an RTX A4000
isolated the magnetic three-centre Rys pass: 222 → 170 ms (ABBA 220 → 168,
BAAB 224 → 171), with identical J/K on the same input. These isolated times
are not A100 workflow timings. See Dupuis, Rys and King, J. Chem. Phys.
65, 111 (1976); Ditchfield, Mol. Phys. 27, 789 (1974).

At fixed GPU count both builds gave bitwise identical energies, isotropic
shieldings and total, diamagnetic and paramagnetic tensors on both molecules.
SCF/CPHF counts stayed 16/8 and 18/8, grid/precision switches 5/10 and 6/12.
Across card counts maximum differences were 1.96e-11 Ha, 0.000039 ppm
isotropic and 0.000373 ppm per shielding tensor component. These test
parallel consistency, not accuracy against experiment.

### 15.15. Multi-GPU initialization and repeated molecular shielding (12 Dec 2026)

Molecular fits start NCCL/RCCL setup alongside basis and integral work. The first
device collective or backend query waits for it. Plane-wave setup remains synchronous.
Both paths can reuse one idle group after all rank streams have finished. GPU order
must match. Live, aborted and unhealthy groups are not lent to another calculation.
`release_cached_devices()` drains both caches and counts only devices as before.
`LOUPDFT_DEVICE_POOL=0` disables retention. The peer path uses no vendor handles.

PBE0/pcSseg-2, §15.9 timing boundary, four distinct A100-SXM4-40GB cards, NCCL 2.30.7.
Seconds, medians of four new calculations per column, one process, water warm-up.
A = `4baf9009b1`, B = new build with caches cleared, R = same build retaining
idle resources. Order ABRRBA then RBAABR (ABBA then BAAB for A/B). No reuse of
orbitals, grids or fitted integrals. NCCL INIT logs showed one initialization per
rank for every A and B run and **none** for R. Teardown and explicit cache drains
are outside these times. This compares fresh groups, not cold Python processes.

| Molecule | GPUs | Setup A | Setup B | Setup R | Full A | Full B | Full R |
|---|---:|---:|---:|---:|---:|---:|---:|
| Alanine | 2 | 0.438 | 0.444 | 0.190 | 0.830 | 0.835 | 0.568 |
| Alanine | 4 | 1.145 | 1.397 | 0.264 | 1.482 | 1.748 | 0.653 |
| Ala4 | 4 | 2.294 | 1.548 | 1.032 | 4.857 | 4.161 | 3.828 |

Ala4 elapsed time fell 14.3% with a fresh group (13.0%, 18.0% by order)
and 21.2% with reuse (19.2%, 25.1%). Setup savings did not all carry through:
SCF medians were 1.404, 1.431 and 1.624 s. Vendor initialization itself varied
between runs; these are workflow differences, not isolated overlap speedups.
Fresh four-card alanine regressed 18.0%, including a 5.13 s solve; prefer one
card for small one-off calculations. Compare within this node, not to the
80 GB node in §15.14.

At each card count, energies, isotropic shieldings and all components of the
total, diamagnetic and paramagnetic tensors matched exactly across A/B/R.
SCF/CPHF counts stayed 16/8 (alanine) and 18/8 (Ala4). Across two and four
cards, alanine differed by at most 2.28e-13 Ha and 0.000053 ppm per tensor
component. RCCL was compile-checked only.

### 15.16. Molecular SCF on one and four GPUs (12 Dec 2026)

The resident solver now factors the fixed AO overlap once per solve. For
`S = Uᵀ U`, the ordinary symmetric problem uses `Xᵀ F X` with `X = U⁻¹`.
Only occupied orbitals are transformed back between steps. The last solve
still returns all canonical orbitals, including the virtual space needed for
shielding. No extra permanent matrix is needed. Mixed XC products no longer
pass through full-size double temporaries; density, potential weights and
accumulation stay in double. Distributed SCF reduces the grid energy and
electron count together with the potential.

PBE0/pcSseg-2, §15.9 tolerances and timing boundary. Before = `7df402bb40`.
Medians in seconds over four independent calculations per build and GPU
count on one A100-SXM4-40GB node. Same-process ABBA then BAAB, water
warm-up, separate libraries with idle communicator reuse on four cards.
Resident SCF and GPU CPHF in both builds. Full includes setup and shielding.

| Molecule | GPUs | SCF before | SCF after | SCF reduction by order | Full before | Full after |
|---|---:|---:|---:|---:|---:|---:|
| Alanine | 1 | 0.305 | 0.269 | 13.0%, 10.9% | 0.589 | 0.550 |
| Alanine | 4 | 0.197 | 0.173 | 17.3%, 10.7% | 0.411 | 0.385 |
| Ala4 | 1 | 3.205 | 3.013 | 6.1%, 6.0% | 8.065 | 8.079 |
| Ala4 | 4 | 1.366 | 1.315 | 1.3%, 7.7% | 3.402 | 3.295 |

Ala4 SCF scaled 2.29× from one to four cards. On one GPU the setup
median rose from 1.484 to 1.675 s, offsetting the SCF saving; the
full calculation was flat. Exchange alone took 1.183 s on one GPU
and 0.314 s on four, essentially unchanged.

SCF/CPHF counts stayed 16/8 and 18/8; grid/precision switches stayed
5/10 and 6/12. At fixed card count the largest changes were 1.41e-11 Ha,
0.000030 ppm isotropic and 0.000062 ppm per total shielding component.
Maximum `|Cᵀ S C − I|` was below 4.6e-13 including virtual columns.
Comparing one to four GPUs after the change, the largest difference
in any total shielding component was 0.000263 ppm.

### 15.17. Dense exact exchange in molecular SCF (13 Dec 2026)

For the early single-precision cycles, a large symmetric exchange product
now covers the lower triangle in rectangular panels. Cross products, including
the magnetic response, still use the full matrix. A single cuBLAS SYRK was
slower than GEMM on both A100 and L4 for the Ala4 block (1064 × 9558).
For the incremental cycles, write `D = B Δ` and `R = B C_ref`. The change is
`M + Mᵀ` with `M = D (R + D/2)ᵀ`. This saves one product per block without
dropping the quadratic term or changing the cached double-precision reference.
Products are still FP32 with FP64 accumulation. The distributed solver reduces
one triangle per symmetric exchange matrix. Fitted columns differ by at most
one per GPU (Ala4: 498/497/497/497 rather than 512/512/512/453).

Same PBE0/pcSseg-2 protocol as §15.16, before = `b0d2fcc306`. Medians in
seconds, four solves per build and GPU count, ABBA then BAAB, on one
A100-SXM4-40GB node. K is the exchange time within SCF, including the guess.

| Molecule | GPUs | K before | K after | K reduction by order | SCF before → after | Full GIAO before → after |
|---|---:|---:|---:|---:|---:|---:|
| Alanine | 1 | 0.01260 | 0.01134 | 14.7%, 6.9% | 0.267 → 0.267 | 0.549 → 0.543 |
| Alanine | 4 | 0.01149 | 0.00996 | 15.7%, 9.7% | 0.176 → 0.177 | 0.382 → 0.380 |
| Ala4 | 1 | 1.18152 | 0.99259 | 16.0%, 16.0% | 3.018 → 2.828 | 8.079 → 7.906 |
| Ala4 | 4 | 0.31470 | 0.25871 | 16.9%, 17.9% | 1.220 → 1.173 | 3.250 → 3.169 |

Ala4 exchange scaled 3.84× and the complete calculation 2.49×. Alanine
saved only 1–2 ms in exchange; the SCF measurements overlap. SCF/CPHF counts
and both switches were unchanged. At fixed GPU count the largest changes
were 7.28e-12 Ha, 0.000088 ppm isotropic and 0.000140 ppm per shielding
component. Across GPU counts the new tensors differed by at most 0.000257 ppm.

### 15.18. Molecular shielding: setup through the final tensor (13 Dec 2026)

Ala4 (43 atoms, 1064 AOs, 1989 auxiliaries), PBE0/pcSseg-2, §15.9 tolerances.
Seconds from a parsed molecule through isotropic shieldings. Each measurement
builds a new fit, grids, guess and response. Water warms the libraries and
communicators; no orbitals, grids or fitted integrals are reused. The first
call in a new process also pays for device and communicator initialization.
`tools/mgpu_bench.py` explicitly releases the latter before each solve.

Each row is a separate **matched** A100 comparison with NCCL on distinct
devices. Medians of ABBA then BAAB for one and four cards, ABBA for two.
Compare within a row: host contention, allocation stalls and memory capacity
vary between nodes. Do not multiply the relative gains.

| Change | 1 GPU before → after | 2 GPUs before → after | 4 GPUs before → after |
|---|---:|---:|---:|
| Initial guess, metric and occupied orbitals (`e55fc63`) | 7.724 → 7.234 | 4.865 → 4.103 | 3.188 → 2.632 |
| Overlap grid construction and distribute Becke weights (`d02efb8`) | 7.011 → 7.187 | 3.938 → 3.879 | 2.599 → 2.404 |
| Magnetic transforms and corrected response predictor (`5aefb75`) | 7.608 → 7.104 | 4.374 → 4.054 | 3.299 → 3.152 |
| Earlier occupied solves and device nuclear factors (`fde33f6`) | 6.505 → 6.307 | 3.746 → 3.506 | 2.285 → 2.159 |
| Quadrature, field contraction and core GIAO (`5c79060`) | 6.322 → 5.975 | 3.436 → 3.170 | 2.117 → 2.000 |
| Direct spherical packing and grouped gathers, first part of `f76e743` | 6.223 → 5.963 | 3.400 → 3.332 | 2.250 → 2.172 |
| Rank-local grid packing and peer reductions, second part of `f76e743` | 5.400 → 5.491 | 3.091 → 3.037 | 1.934 → 1.900 |

The last comparison used 80 GB SXM4 cards. Installing the ordered fine
grid took 40 → 16 ms on four cards, 43 → 19 ms on two and 27 → 29 ms on
one. The single-card wall time rose 1.7% in that comparison. On four cards
the SCF exchange scaled 3.72×, the response 3.43× and the complete workflow
2.89×. Setup still cost 0.505 s, versus 0.751 s on one GPU. Separately, the
high-level `shielding` wrapper now screens for a safe orbital overlap with a
shifted Cholesky factorization. Marginal cases still use the original
eigenvalue test at 1e-7 to decide on an even-tempered fit.

The occupied solver uses invariant-subspace refinement between full
diagonalizations (see [arXiv:1307.6439](https://arxiv.org/abs/1307.6439)).
It rejects small gaps, poor overlap conditioning or failed residual and
orthogonality checks. A failed trial repeats that step with the dense
solver; the initial and final eigensystems are always complete. Set
`LOUPDFT_GTO_RECYCLE=0` to disable or `2` to request diagnostics. Idle
molecular handles release their large arenas.

For dense hybrid response on suitable NVIDIA GPUs, a TF32 predictor
is followed by explicit residual replacement and refinement using the
original exchange precision. `LOUPDFT_CPHF_TF32=0` disables this predictor.
On Ala4 the change increased CPHF iterations from 8 to 10 but reduced
four-card CPHF time from 398 to 330 ms. All rows used 18 SCF cycles.
On four or more ranks with at least 512 AOs, eligible native shielding
calculations also evaluate the core and its magnetic derivatives on the
GPUs. The default retains overlapped host evaluation for smaller cases,
ECPs, ghost or finite nuclei, nonzero common origins and shells above f.
`LOUPDFT_GTO_CORE_GIAO=0` selects the host path.

At fixed GPU count the largest changes across those paired comparisons
were below 6e-11 Ha, 0.00010 ppm isotropic and 0.00032 ppm per tensor
component. In the last comparison the two builds agreed exactly at fixed
count. The largest component difference across one, two and four cards
and both transports was 0.000311 ppm. Direct peer reduction avoids
resizing staging buffers on fully connected groups of up to eight ranks;
the previous peer path failed intermittently on Ala4 without NCCL.
Seven physical four-card runs switching between peer and NCCL passed,
as did 27 NCCL and 23 peer regression cases. ROCm was compile-checked only.

### 15.19. Coarse hybrid SCF predictor (13 Dec 2026)

For single-precision dense exchange on fast-FP64 NVIDIA GPUs (SM80 or
newer, at least 512 AOs), use TF32 products in the initial Fock build and
at most eight coarse iterations. This requires a coarse switch of at least
1e-2 and a single-precision switch of at most 1e-4. The grid switch rebuilds
the Fock matrix at the same density with the normal exchange precision
before convergence can be accepted. Set `LOUPDFT_GTO_SCF_TF32=0` to disable
or `1` to also try this on smaller systems and slower-FP64 CUDA hardware.
This does not change the fine grid, SCF thresholds, COSX, or response solver.

Matched A100 SXM4 80 GB timings against `f76e743`, §15.18 protocol. Ala8
uses pcSseg-1 (907 AOs, 157 occupied, 3865 auxiliaries) to keep the same
in-core fit on every device count. Its measurements use ABBA only.

| System | 1 GPU before → after | 2 GPUs before → after | 4 GPUs before → after | New 4-GPU speedup |
|---|---:|---:|---:|---:|
| Ala4/pcSseg-2 | 5.346 → 5.132 | 3.000 → 2.975 | 1.912 → 1.875 | 2.74× |
| Ala8/pcSseg-1 | 11.122 → 10.652 | 6.425 → 6.180 | 3.961 → 3.846 | 2.77× |

The four-card SCF time fell 7.4% and 7.8% respectively. Both peptides took
18 SCF cycles, six on the coarse grid, and ten CPHF iterations. The new
SCF products ran only on the two peptides, not water or alanine. Maximum
paired changes: 1.41e-11 Ha, 0.000060 ppm isotropic and 0.000142 ppm per
tensor component. Across GPU counts the largest Ala8 differences were
0.000400 ppm isotropic and 0.001241 ppm per component. Its response scaled
3.75×, but setup took 1.074 s on four GPUs versus 1.210 s on one.

### 15.20. Initial density, coarse grid and occupied solves (13 Dec 2026)

For large all-electron systems the initial MINAO density can be formed
directly from the occupied atomic natural orbitals used by PySCF. Solve
`S X = S_cross` only when a shifted Cholesky test certifies that PySCF
would keep every AO. Marginal overlaps, ECPs, ghosts, Cartesian bases and
super-heavy atoms use the general projection. A supplied density still
takes precedence. The coarse and fine Becke partitions now both run on
the GPUs in the overlapped native solve. Both public grids are finalized
even when the iteration limit prevents a switch.

The guarded occupied solver also covers basis sets with up to 20% occupied
orbitals. A separate four-card Ala8 crossover reduced the total SCF advance
time from 221 ms (dense) to 46 ms (15 of 15 refinements accepted). Neither
the final canonical eigensystem nor the convergence criteria changed.

Matched `59fb6ef` → `6f88d3c`, A100 SXM4 80 GB, §15.19 protocol:

| System | 1 GPU before → after | 2 GPUs before → after | 4 GPUs before → after | Four-card setup |
|---|---:|---:|---:|---:|
| Ala4/pcSseg-2 | 5.093 → 4.965 | 2.912 → 2.774 | 1.840 → 1.747 | 0.487 → 0.374 |
| Ala8/pcSseg-1 | 11.113 → 10.935 | 6.184 → 5.564 | 3.795 → 3.255 | 1.021 → 0.630 |

The Ala8 3.36× ratio includes a single-card device creation stall (1.160 s
versus 0.021 s in the other sample). The four-card improvement was 14.2%.
Both peptides still required 18 SCF cycles and ten CPHF iterations.
Maximum paired differences were 1.28e-11 Ha, 0.000086 ppm isotropic and
0.000253 ppm per component. Across GPU counts the largest differences
were 0.000436 ppm isotropic and 0.001346 ppm per component.

### 15.21. Device fitting and cumulative molecular GIAO comparison (13 Dec 2026)

Large uncompressed Coulomb fits now keep the inverse Cholesky factor on
the device. The public raw metric is still returned. A rejected pivot test
uses the original spectral fit. On several GPUs the root sends each rank
only its interleaved rows before the first raw-integral collective. This
avoids a second host matrix (30.2 MiB on Ala4, 114.0 MiB on Ala8) and the
round trip through host memory. An isolated four-card ABBA/BAAB comparison
against downloading and re-uploading the same factor reduced median fit
time from 240 to 227 ms on Ala4 and 425 to 384 ms on Ala8. J was identical
for the test density in both orders.

Direct same-process comparison against `42ae69acd7` on **one** four-card
A100 SXM4 80 GB node. PBE0, def2-universal-jkfit, grid 0 → 3, 1e-10 Ha
energy change, 1e-7 SCF commutator and CPHF tolerance. Each time includes
fresh setup through the final isotropic shieldings, starting at an already
parsed molecule after water warm-up. No geometry-dependent data were
reused. Device and communicator initialization in a fresh process, parsing
and teardown are outside this timing. Distinct devices, NCCL, resident SCF
and device CPHF verified. As in §15.19, four samples per build on one and
four cards for Ala4 (ABBA + BAAB); two otherwise (ABBA).

| System | GPUs | Before (s) | After (s) | Wall time saved | New scaling |
|---|---:|---:|---:|---:|---:|
| Ala4/pcSseg-2 | 1 | 7.096 | 4.878 | 31.3% | 1.00× |
| | 2 | 4.407 | 2.712 | 38.5% | 1.80× |
| | 4 | 2.913 | 1.616 | 44.5% | 3.02× |
| Ala8/pcSseg-1 | 1 | 15.301 | 10.726 | 29.9% | 1.00× |
| | 2 | 10.302 | 5.381 | 47.8% | 1.99× |
| | 4 | 7.772 | 3.026 | 61.1% | 3.54× |

Ala4 four-card gains were 43.6% and 44.7% in the two orders. The Ala8
one-card runs were 11.280 and 10.173 s, including 1.179 and 0.017 s in
device creation. Relative to the faster one-card sample the two- and
four-card ratios are 1.89× and 3.36×. Do not infer universal linear scaling.

Ala4 setup, SCF and response took 0.559/2.156/2.165 s on one card and
0.318/0.672/0.624 s on four. Their respective excesses over ideal 4×
scaling are 178/133/83 ms (separate medians). The SCF evaluations alone
scaled 3.63×, exchange 3.76× and CPHF 3.60×. Hitting 3.6× end to end would
require another 261 ms off the four-card path at the same one-card time.
Even perfect setup scaling alone would not close the gap.

**Accuracy.** All 54 calculations converged. The peptides used 18 SCF
cycles; CPHF took 8 iterations before and 10 after. All updated multi-GPU
results passed the `tools/mgpu_bench.py` gates against their own one-card
results. Maximum differences were 6.19e-11 Ha and 0.000436 ppm isotropic
(0.001346 ppm per tensor element). At fixed GPU count the old versus new
isotropic and component differences were at most 0.000317 and 0.000970 ppm.

An additional **cross-version** 1e-10 Ha check passed for Ala4 but failed
for Ala8 (2.60e-10 Ha). In a separate four-card run, forcing dense solves
and FP64 exchange and XC throughout still gave a 1.62e-10 Ha difference
between versions. Independent full-precision J, K and XC evaluations at
the returned orbitals reproduced that difference. Updated mixed one- and
four-card Ala8 energies were both within 1.73e-11 Ha of the updated
four-card FP64 solve. This is not bitwise equivalence to the old code.
Physical regression checks: 31 NCCL and 5 peer cases, including rejected
Cholesky fits. ROCm was compile-checked, not timed.

### 15.22. Molecular shielding: fitting, magnetic integrals and SCF (13 Dec 2026)

Same dense PBE0 inputs, tolerances and warm-process timing boundary as
§15.21. Each comparison below used distinct libraries in the same process,
water warm-up and fresh molecular calculations. Compare builds **within**
each experiment, not absolute times across nodes. All times are medians.

**Fitting.** Each GPU can evaluate its next Cartesian integral block while
the vendor collective gathers the current spherical panel. The peer path
keeps the original order. No second panel or change to the order of the
fitted products is needed. Compared to `b232763` on A100 SXM4 80 GB,
ABBA then BAAB, all 32 test-density Coulomb matrices matched exactly.

| Metric and fit, excluding handle creation | 2 GPUs (ms) | 4 GPUs (ms) |
|---|---:|---:|
| Ala4/pcSseg-2 | 277 → 265 | 197 → 177 |
| Ala8/pcSseg-1 | 484 → 471 | 339 → 317 |

A separate ABBA including the complete workflow gave identical shielding
tensors at fixed GPU count. Ala4 went from 1.604 to 1.581 s on four GPUs
but from 2.667 to 2.708 s on two. The fitting gain alone is not evidence
of end-to-end speedup.

**Magnetic response.** Store only the lower Cartesian triangle for each
London dipole: `3 nc (nc+1)/2` instead of `3 nc²` doubles per auxiliary
component. Transform each distinct-centre pair once and recover the other
half by antisymmetry. Only one triangle of the magnetic Coulomb result
crosses the network. The MINAO guess reuses immutable atomic ANO tables,
never a molecular overlap, projection, density or grid.

Paired comparison after the fitting overlap, A100 SXM4 80 GB. ABBA and
BAAB on four cards and on one for Ala4; ABBA on one for Ala8. Magnetic
J/K and full setup-through-shielding time in seconds:

| System | J/K, 1 GPU | J/K, 4 GPUs | Full, 1 GPU | Full, 4 GPUs |
|---|---:|---:|---:|---:|
| Ala4 | 0.995 → 0.802 | 0.279 → 0.236 | 4.933 → 4.698 | 1.640 → 1.554 |
| Ala8 | 1.669 → 1.446 | 0.442 → 0.388 | 10.742 → 10.527 | 3.118 → 2.992 |

**Occupied alignment and ordinary integrals.** Near the precision switch
the overlap of the two occupied spaces is almost orthogonal. Apply a
quadratic inverse square root about the identity (Higham, *Functions of
Matrices*, 2008, ch. 4). Accept only for `||UᵀU − I||F < 1e-13`, otherwise
use the original SVD including reflections. The two peptides avoided six
and seven SVDs per solve respectively. A deliberately early precision switch
on distorted water exercised the SVD fallback on one and three logical ranks.
Stored fits also skip writing the transpose of off-diagonal shell pairs;
direct fits still need the full matrix.

Separate paired test on A100 SXM4 80 GB, same orders as above. Two-card
times are two new-build samples. Full wall time in seconds:

| System | 1 GPU before → after | 2 GPUs after | 4 GPUs before → after | 4 GPU savings by order |
|---|---:|---:|---:|---:|
| Ala4 | 4.694 → 4.639 | 2.531 | 1.576 → 1.511 | 4.4%, 4.8% |
| Ala8 | 10.522 → 10.412 | 5.171 | 3.000 → 2.931 | 1.5%, 2.7% |

SCF evaluations scaled 3.80× and 3.88×, but full calculations scaled
3.07× and 3.55×. Ala8's one-card samples took 10.992 and 9.832 s,
including 1.198 and 0.018 s in fit handle creation. Relative to the
faster sample the speedup was 3.35×. For Ala4, setup, SCF and response
exceeded ideal four-way scaling by 143, 123 and 83 ms, respectively.
The 3.6× target would require another 222 ms at unchanged one-card time.

**Incremental XC.** Project both the orbital difference and the sum in
one FP32 product. The density, gradient and potential weights remain FP64.
On a separate A100 SXM4 **40 GB** node the new product ran 768 and 1792
times per calculation, respectively. All fits and work arrays stayed on
device. ABBA on one card, ABBA then BAAB on four, two new samples on two.
The four-card SCF evaluations fell from 539 to 531 ms and 1042 to 1031 ms.
Energies and shielding tensors matched exactly between builds.

| System | Full, 1 GPU (s) | 2 GPUs (s) | Full, 4 GPUs (s) | New 2 / 4 GPU scaling |
|---|---:|---:|---:|---:|
| Ala4 | 4.936 → 5.311 | 2.595 | 1.535 → 1.525 | 2.05× / 3.48× |
| Ala8 | 11.761 → 11.638 | 5.837 | 3.059 → 3.018 | 1.99× / 3.86× |

Ala4 one-card SCF improved 2.232 → 2.198 s, but handle creation took
14/410/833/409 ms in ABBA order. Setup outweighed the SCF improvement.
Using the faster new one-card sample gives 3.35× for Ala4 and 3.81× for
Ala8. Memory headroom also affects whether optional caches fit. These
ratios do not demonstrate universal near-linear scaling.

**Accuracy.** Both peptides converged in 18 SCF cycles and 10 CPHF
iterations throughout. Across the paired tests at fixed GPU count, maxima
were 1.82e-11 Ha, 0.000433 ppm isotropic and 0.001460 ppm per tensor
element. The last build differed from its own one-card results by at most
2.46e-11 Ha, 0.000372 ppm isotropic and 0.000778 ppm per component.
33 NCCL and 5 peer regression cases passed on the 40 GB node. HIP was
compile-checked only. An additional comparison of the **same binary**
after the fitting overlap on different allocations gave 1.64e-10 Ha
difference on four-card Ala4, above 1e-10 Ha; the isotropic difference
was 0.000048 ppm. The cause of the cross-allocation shift is unresolved.

### 15.23. Molecular shielding: occupied fields and screened fitting rows (13 Dec 2026)

**Field assembly (`7dd8308`).** In-core native DF hybrids now apply the
magnetic potentials to the occupied orbitals on the GPU. Only three
`nao × nocc` blocks per field have to reach the host, not three square AO
matrices. The raw potential APIs still return full matrices. The basis
transforms sent by Python are shared angular blocks instead of dense
atom-by-atom matrices: 2,840 versus 47,451,432 bytes on Ala4, and 2,280
versus 147,781,128 bytes on Ala8. This is transform traffic, not peak memory.

Same warm-process wall boundary and chemistry as §15.21. `daf123f` →
`7dd8308`, A100 SXM4 80 GB, ABBA then BAAB on four cards and on one-card
Ala4, ABBA on one-card Ala8, two new samples on two cards. Seconds:

| System | 1 GPU | 2 GPUs after | 4 GPUs | 4 GPU response | 4 GPU wall savings by order |
|---|---:|---:|---:|---:|---:|
| Ala4 | 4.643 → 4.597 | 2.477 | 1.582 → 1.472 | 0.586 → 0.536 | 3.6%, 7.8% |
| Ala8 | 10.501 → 10.493 | 5.148 | 2.916 → 2.901 | 1.290 → 1.262 | 1.0%, 0.5% |

Paired energies matched; maximum tensor difference was 9.75e-7 ppm.
Using the faster new one-card sample gives 3.12× and 3.43×. Ala8's two
one-card fit constructors took 1,238 and 34 ms. Projecting on **every**
CG iteration instead increased four-card Ala4 solve time by about 3%
in both orders in a separate trial. The solver retains its triangular
antisymmetric reduction.

`LOUPDFT_GTO_FUSE_GIAO=1` requests joint ordinary and magnetic three-centre
integrals on eligible distributed NMR Cholesky fits. It reuses packed
Cartesian moments on the first magnetic contraction. Spectral fits and
cases without headroom on every rank use separate passes. Not enabled by
default: on four 40 GB cards Ala4's combined fit and magnetic J/K fell
from 439 to 430 ms but the cache needed about 9.3 GiB per rank. On four
80 GB cards the extra fitting time also offset most of the response gain.
A separate low-angular kernel split was dropped: on an L4, 770 AOs,
the ordinary and raised integral times both increased in both orders.

**Screened fit (`ca70579`).** The existing primitive screen leaves
entire orbital shell pairs empty. Transforming within a shell and then
along the auxiliary axis cannot make these rows nonzero. Omitting them
during the fit reduced the observed four-card GEMM heights from 566,580
to 324,954 (Ala4) and 411,778 to 185,944 (Ala8), with no new cutoff.
This build restores the zeros before SCF and needs scratch for a second
shard. Two-card Ala4 retained dense fitting under the memory guard.

Matched `7dd8308` → `ca70579`, A100 SXM4 40 GB, four-card ABBA then BAAB,
two new samples each on one and two cards. Seconds:

| System | 1 GPU after | 2 GPUs after | 4 GPUs | 4 GPU fit | 4 GPU wall savings by order |
|---|---:|---:|---:|---:|---:|
| Ala4 | 4.900 | 2.548 | 1.525 → 1.462 | 0.179 → 0.146 | 3.8%, 4.7% |
| Ala8 | 11.577 | 5.524 | 2.910 → 2.835 | 0.328 → 0.262 | 3.1%, 2.3% |

Same-count maxima were 3.64e-11 Ha and 0.000099 ppm per tensor component.
Against one card the maxima were 7.64e-11 Ha, 0.000343 ppm isotropic and
0.000809 ppm per component. Both peptides took 18 SCF cycles and ten CG
iterations. 42 NCCL and 13 peer checks passed. The apparent 4.08× speedup
for Ala8 includes 837 and 633 ms of one-card initialization and a slower
SCF than on the 80 GB node. It is not evidence of superlinear arithmetic.

**Keep the screened fit through response (`714e2b1`).** An inverse
pair map supplies exact zeros to J, exchange, magnetic integrals and
CPHF. No restoration buffer. The largest distributed fitted shard,
including that map, fell from 2.102 to 1.208 GiB for Ala4 and from
2.967 to 1.341 GiB for Ala8 on four cards. These are stored fit bytes,
not a reduction in reserved device memory: the arena can use the
difference for wider panels. Both two- and four-card runs used the
reduced GEMM heights above. The one-card layout did not change.

Matched `ca70579` → compact path, same 40 GB protocol (storage reporting
updated afterwards). Medians in seconds:

| System | 1 GPU after | 2 GPUs after | 4 GPUs | 4 GPU fit | 4 GPU SCF | 4 GPU response |
|---|---:|---:|---:|---:|---:|---:|
| Ala4 | 4.888 | 2.410 | 1.484 → 1.413 | 0.148 → 0.129 | 0.687 → 0.659 | 0.552 → 0.535 |
| Ala8 | 11.595 | 5.402 | 2.877 → 2.744 | 0.261 → 0.244 | 1.233 → 1.154 | 1.271 → 1.249 |

Four-card wall savings by order were 6.8%, 3.3% and 3.7%, 4.4% respectively.
Ala4 scaled 3.46× by medians or 3.32× from the faster single-card run.
Ala8's 4.23× includes 740 ms of single-card creation and 4.94 s of SCF;
the 80 GB node took only 4.19 s for the latter. Do not extrapolate this
ratio. Across four-card builds, maximum changes were 3.46e-11 Ha,
0.000218 ppm isotropic and 0.001096 ppm per component. Across GPU counts
in the new build: 7.01e-11 Ha, 0.000272 and 0.000857 ppm respectively.
Unchanged 18 SCF cycles and ten CG steps; 42 NCCL and 13 peer checks passed.

### 15.24. Magnetic overlap exchange and concurrent core integrals (13 Dec 2026)

For the occupied overlap correction, write `L = -Co^T S1 Co` and use the
cached `Y_P = B_P Co`. The contribution `K[2 Co L Co^T] Co` is exactly
`2 sum_P Y_P L (Y_P^T Co)`. This avoids unpacking B and forming three AO
squares. The in-core projected DF path uses it in FP64 for `3 nocc <= nao`.
This is **not** a shortcut for the unrelated left factors of CG. An FP32
reassociation of those products passed accuracy but increased the combined
CG/nuclear call from 224 to 231 ms and 694 to 768 ms on four A100 80 GB
GPUs. Both orders lost on both systems, so the iterative change was dropped.

For the magnetic three-centre integrals, reduce the `BC'` contributions
to all raw-shell owners at once. Each rank consumes just its own segment
of the reduced panel. Pad unequal tails with zeros, including owners with
no shells. Limit all segments together to 256 MiB in existing workspace
and preserve the one-panel peer staging limit. Narrow arenas retain
one-destination reductions. The monitored two- and four-rank paths copied
1,308 and 4,199 MiB of reduced segments respectively for Ala4 and Ala8
(total over the owners, not bytes transmitted).

Matched `714e2b1` → `b08e070`, A100 SXM4 40 GB, same inputs and timing
boundary as §15.21. One card ABBA, four cards ABBA then BAAB, two new
samples on two cards. Times in seconds:

| System | GPUs | Occupied correction | Full response | Full calculation |
|---|---:|---:|---:|---:|
| Ala4 | 1 | 0.130 → 0.013 | 1.974 → 1.856 | 4.863 → 5.181 |
| | 2 | 0.007 | 0.948 | 2.331 |
| | 4 | 0.036 → 0.004 | 0.536 → 0.502 | 1.407 → 1.369 |
| Ala8 | 1 | 0.417 → 0.075 | 5.094 → 4.748 | 11.569 → 11.127 |
| | 2 | 0.038 | 2.235 | 5.242 |
| | 4 | 0.101 → 0.020 | 1.247 → 1.161 | 2.788 → 2.650 |

The main gain was the occupied contraction. Magnetic J/K itself changed
only 217.5 → 216.3 and 378.7 → 375.3 ms on four cards; the latter was
not faster in both orders. Four-card response improved in both orders
by 6–7%. The one-card Ala4 wall regression includes 399 and 850 ms
inside `cudaMalloc` in the new runs; do not infer a wall speedup from
response alone. Across four-card builds, energy was identical and the
largest isotropic/tensor changes were 0.000076/0.000236 ppm.

**Overlap core and metric.** On eligible distributed NMR Cholesky builds,
rank zero factors the metric while the other GPUs compute disjoint AO
rows of S, H and their six field derivatives. These remain usable when
the pivot test rejects the factorization. The original host eligibility
rules and `LOUPDFT_GTO_CORE_GIAO=0` control still apply.

Compared with `b08e070` on four A100 SXM4 40 GB cards (ABBA + BAAB),
combined fit and core calls decreased in both orders, 151 → 134 ms and
255 → 240 ms. Full times were 1.405 → 1.367 s and 2.646 → 2.626 s.
Ala8 wall changed by +0.1% and −0.7% by order. All four-card energies
and shielding tensors were identical across builds. Both the overlap
and preceding comparison passed 43 NCCL and 13 peer regression cases.

| System | 1 GPU | 2 GPUs | 4 GPUs | 4× speedup vs fastest single sample | Excluding creation on both sides, medians |
|---|---:|---:|---:|---:|---:|
| Ala4 | 4.758 s | 2.343 s | 1.367 s | 3.34× | 3.40× |
| Ala8 | 11.263 s | 5.242 s | 2.626 s | 4.25× | 4.06× |

Two samples each on one and two cards. One-card Ala4 creation took 12
and 400 ms. Ala8's one-card SCF alone took 4.94 s versus about 4.15 s
on 80 GB devices; the high ratio does not generalize. On Ala4, the
18 SCF evaluations scaled 2.020 → 0.505 s, whereas DIIS and orbital
updates still took 55 ms at either count. The full workflow is not at
90% four-card efficiency on this smaller case. Same-build rank changes
were at most 7.01e-11 Ha, 0.000275 ppm isotropic and 0.000865 ppm per
tensor component. Both peptides took 18 SCF cycles and ten CG steps.

### 15.25. Molecular shielding: a compact single-card baseline (13 Dec 2026)

`8ed9776` uses the same exact screened-row representation as §15.23 on
one GPU when the full unsplit B fits. Host, split, direct, local and
spectrally truncated fits keep their original layouts. No new screening
threshold. `sparse_bytes` counts the actual B and inverse map, not the
arena reservation; the freed space is available for wider work panels.
The automatically planned arena is still sized from the dense triangle.

Matched `6eef3e9` → `8ed9776`, A100 SXM4 40 GB, one card ABBA and BAAB,
two samples each on two and four cards with the updated implementation.
Same §15.21 inputs and measurement boundary. Seconds unless noted.

| System | Stored B and map, 1 GPU (GiB) | 1 GPU, full | 1 GPU excluding creation | 2 GPUs, full | 4 GPUs, full |
|---|---:|---:|---:|---:|---:|
| Ala4 | 8.40 → 4.82 | 4.960 → 4.936 | 4.552 → 4.348 | 2.364 | 1.447 |
| Ala8 | 11.86 → 5.36 | 11.186 → 10.536 | 10.476 → 9.879 | 5.248 | 2.670 |

One-card setup excluding handle creation fell from 477 to 376 ms and
810 to 548 ms. SCF evaluations fell from 2.018 to 1.907 s and 4.629
to 4.380 s. Full one-card Ala4 wall changed by +4.3% and −4.5% in
the two orders (370–835 ms in allocation on the compact runs); without
creation the savings were 4.2% and 5.2%. Ala8 wall improved by 6.3%
and 5.5%. There is no consistent one-card wall win on the smaller case.

Four-card ratios against the faster updated one-card sample were 3.28×
and 3.94×, or 3.06× and 3.75× using medians excluding handle creation
on both sides. One-card Ala8 still has a cache-capacity disadvantage.
All runs used 18 SCF cycles and ten CG steps. The largest one-card
changes were 6.37e-12 Ha, 0.000600 ppm isotropic, 0.001390 ppm component;
across card counts 7.64e-11 Ha, 0.000658 ppm and 0.001749 ppm. The
43 NCCL and 13 peer checks include Cartesian and spherical calculations
against a separate full-triangle host fit.

### 15.26. Screened magnetic transforms and cache-matched scaling (13 Dec 2026)

Use the existing screened-pair map when transforming Cartesian dipoles.
A missing pair produces three zero field entries without reading the raw
panel. This works for streamed and jointly prepared dipoles; it needs
no additional memory or screening threshold. The separate host fit still
uses fully initialized panels. On the smaller 467-AO Ala4/pcSseg-1 case
on an L4, magnetic J/K improved by 3.1% in both orders.

Matched `8ed9776` → screened transform, four **A100 SXM4 80 GB** devices
in one process. Same §15.21 inputs and boundaries. Four cards ABBA then
BAAB, one ABBA, two new samples on two cards. Allocation tracing observed
one successful full FP32 exchange-cache allocation per rank, even on one
card. Magnetic clears of at least 64 MiB dropped from 37.1 and 45.7 GiB
summed over the four cards to zero. This counts writes, not peak memory.

| System | Magnetic J/K, 1 GPU (ms) | Magnetic J/K, 4 GPUs (ms) | Full, 1 GPU (s) | Full, 2 GPUs (s) | Full, 4 GPUs (s) |
|---|---:|---:|---:|---:|---:|
| Ala4/pcSseg-2 | 761 → 729 | 211 → 202 | 4.246 → 4.215 | 2.288 | 1.331 → 1.328 |
| Ala8/pcSseg-1 | 1,437 → 1,378 | 365 → 355 | 9.069 → 9.046 | 4.704 | 2.596 → 2.577 |

Magnetic J/K improved in both four-card orders (4.0%, 4.3% and 2.7%,
2.9%). Ala8 full wall was mixed (+0.5%, −1.1%). Energies and shielding
tensors at fixed rank count agreed exactly. Across counts, maxima were
7.64e-11 Ha, 0.000658 ppm isotropic and 0.001749 ppm per component.
Both peptides converged in 18 SCF cycles and ten CG steps. Targeted
checks passed on NCCL (9) and peer transport (7).

| Updated calculation | 2 GPUs vs 1 | 4 GPUs vs 1 | SCF evaluations, 4 vs 1 | Response, 4 vs 1 | CG plus nuclei, 4 vs 1 |
|---|---:|---:|---:|---:|---:|
| Ala4 | 1.84× | 3.17× | 3.82× | 3.66× | 3.81× |
| Ala8 | 1.92× | 3.51× | 3.92× | 3.88× | 3.95× |

These are ratios of medians. Using the faster one-card sample gives
3.17× and 3.50× on four cards. The full workflow does not reach 90%
four-card efficiency. To reach it at this single-card speed would require
cutting another 160 and 70 ms. Exposed setup exceeded ideal scaling by
91 and 161 ms, full SCF by 136 and 110 ms and response by 42 and 35 ms
(separate medians). The SCF evaluations alone accounted for only 22
and 19 ms of excess; the first guess, orbital updates and final solve
do not scale like repeated J/K and XC evaluations.

### 15.27. Device-only auxiliary metric for NMR (13 Dec 2026)

For automatic in-core NMR fits that have room to regenerate the metric
within the unpack workspace, integrate only lower shell pairs, retaining
whole diagonal blocks. Both spherical transforms are shell local. The
pivot test still uses the original diagonal and the same threshold.
A rejected factor regenerates the full metric for the spectral solve.
On success `fit.metric` does so only on first access, using the original
native basis. Explicit arena sizes and insufficient scratch keep the
eager path. There is no new cutoff or change to the inverse factor.

Against `607bba6898`, four A100 SXM4 80 GB, dense PBE0, warm process
with fresh fits and grids as in §15.26. ABBA + BAAB on four cards;
two new samples each on one and two. Median seconds through shielding:

| System | 1 GPU | 2 GPUs | 4 GPUs, before → after | 4-GPU gain by order | 2× / 4× speedups vs 1 |
|---|---:|---:|---:|---:|---:|
| Ala4/pcSseg-2 | 4.140 | 2.275 | 1.336 → 1.310 | 5.8%, 1.2% | 1.82× / 3.16× |
| Ala8/pcSseg-1 | 9.240 | 4.628 | 2.685 → 2.560 | 4.1%, 5.5% | 2.00× / 3.61× |

Ala8's one-card runs took 8.891 and 9.589 s. Device allocation during
SCF initialization took 18 and 731 ms respectively. Using the **faster**
one-card samples gives 1.81× / 3.14× on Ala4 and 1.92× / 3.47× on
Ala8. The exchange cache fit on every rank. Whole-workflow four-card
efficiency is not reliably 90%. The response alone reached 3.64× and
3.87×; SCF evaluations reached 3.74× and 3.87×. Ala4's setup, entire
SCF and response exceeded ideal four-card times by 91, 140 and 44 ms.

Metric-sized device-to-host copies dropped from 30.2 and 114.0 MiB to
zero through shielding. Explicit queries afterwards transferred exactly
one matrix each and took 11 and 53 ms at the median. Four-card fitting
fell from 122 to 113 ms and 338 to 171 ms. The latter baseline included
two 466–467 ms fits as well as two 209–211 ms fits; the new range was
170–174 ms. Do not extrapolate the median reduction to every fit.

All runs took 18 SCF cycles and ten CG steps. The matched four-card
energies, shielding tensors and diamagnetic and paramagnetic parts were
identical. Across GPU counts the largest differences were 3.10e-11 Ha,
0.000646 ppm isotropic and 0.001758 ppm componentwise. Comparing separate
allocations of the **unchanged** four-GPU reference in §§15.26–27 gave
an Ala4 difference of 1.49e-10 Ha, above the 1e-10 Ha same-run gate;
cross-host energy reproducibility at that level is not established.
Targeted NCCL (13) and peer (11) checks passed, including first metric
access after response and rejected Cholesky pivots.

### 15.28. Reclaimable exchange workspace (13 Dec 2026)

Use spare space at the high end of each rank's arena for the unpacked
FP32 exchange cache. An ordinary allocation can reclaim that space at
any time; the next exchange then refills the cache on its owning stream.
No panel is narrowed to preserve this optional copy. Without the space,
the previous memory guard and uncached fallback still apply.

Compared with `62f9109838` on four A100 SXM4 80 GB GPUs, same inputs and
timing as §15.27. The first FP32 exchange read from the arena on **every**
rank instead of making a separate allocation. Cumulative allocation
requests across four devices fell from 40.00 to 31.61 GiB on Ala4 and
56.56 to 44.72 GiB on Ala8. These are not peak VRAM measurements.

| System | 1 GPU (s) | 2 GPUs (s) | 4 GPUs, before → after (s) | 2 / 4 GPUs vs 1 | SCF evaluations / response, 4 vs 1 |
|---|---:|---:|---:|---:|---:|
| Ala4/pcSseg-2 | 4.171 | 2.276 | 1.375 → 1.318 | 1.83× / 3.16× | 3.80× / 3.66× |
| Ala8/pcSseg-1 | 8.901 | 4.636 | 2.545 → 2.548 | 1.92× / 3.49× | 3.88× / 3.86× |

Four-card SCF initialization fell from 66 to 53 and 70 to 59 ms.
Ala4 wall improved 5.2% and 2.8% by order; Ala8 was mixed (1.0% slower
and 4.1% faster). One-card Ala8 took 8.897 and 8.905 s. Against the
faster single samples, full speedups were 3.15× and 3.49× on four cards.
Matched four-card energies and shielding components agreed exactly.
Across counts the largest differences were 3.10e-11 Ha, 0.000646 ppm
isotropic and 0.001758 ppm componentwise, with 18 SCF cycles and ten CG
steps. Targeted NCCL (16) and peer (14) checks passed.

### 15.29. Parallel grid scoring and reuse of orbital workspace (13 Dec 2026)

Score spatial chunks on the existing rank workers. Keep stable ties and
the original point order within a chunk, including for COSX. The grid's
orbital values and gradients can use spare workspace below the exchange
cache. If reclaimed, the grid uses the original separate allocation or
recomputes the orbitals. This also applies when switching to an Ozaki
product that can take more scratch while reading the orbitals.

On one workstation GPU with four logical ranks, grid installation alone
on Ala4/pcSseg-1 improved in both orders (9.53 → 8.62 and 6.38 → 5.44 ms).
Installing a coarse grid, evaluating XC twice and replacing the grid
avoided four allocations totaling 335.5 MiB and fell from 21.16 to
17.17 ms overall. These are isolated controls, not scaling measurements.

Against `6765b1be17` on four physical A100 SXM4 80 GB GPUs, same PBE0
inputs, fresh fits and timing boundary as §15.28. Four-card ABBA + BAAB,
two samples each on one and two. Median wall times:

| System | 1 GPU (s) | 2 GPUs (s) | 4 GPUs, before → after (s) | 2 / 4 GPUs vs 1 | SCF evaluations / response, 4 vs 1 |
|---|---:|---:|---:|---:|---:|
| Ala4/pcSseg-2 | 4.151 | 2.244 | 1.295 → 1.282 | 1.85× / 3.24× | 3.76× / 3.69× |
| Ala8/pcSseg-1 | 8.935 | 4.613 | 2.505 → 2.496 | 1.94× / 3.58× | 3.89× / 3.90× |

Grid installation on four cards fell from 17.55 to 9.55 and 29.36 to
16.95 ms. The grid switch no longer freed a separate coarse cache.
Cumulative device allocations fell another 0.70 and 0.91 GiB across
the four cards. Wall improved by 4.3% and 1.2% by order on Ala4; on
Ala8 it was mixed (1.6% faster, 0.6% slower). All four-card energies
and shielding components, including separate dia/para terms, agreed
exactly. Across counts, maxima were 3.10e-11 Ha, 0.000646 ppm isotropic
and 0.001758 ppm componentwise. Both cases took 18 SCF cycles and ten
CG steps. Targeted NCCL and peer checks each passed 27 cases.

Against the faster one-card samples, four-card speedups were 3.22× and
3.58×. Reaching 90% efficiency would require another 136 and 16 ms.
Setup exceeded ideal scaling by 89 and 124 ms, the whole SCF by 116
and 107 ms and the response by 38 and 27 ms. The orbital advances alone
cost 55 and 45 ms at all three rank counts.

**Repeated host setup.** After the comparison above, native SCF reuses
parsed shell definitions for packaged PySCF auxiliary bases. It still
builds a fresh auxiliary molecule for each geometry. Local files, custom
basis dictionaries and automatically generated bases use PySCF directly.
Isolating `def2-universal-jkfit` construction on the host gave 4.60 →
1.57 and 5.26 → 1.50 ms by order on Ala4, 4.95 → 1.69 and 5.08 → 1.66 ms
on Ala8. Atom, basis and environment arrays matched PySCF exactly. These
savings are not included in or added to the GPU timings above.

### 15.30. SCF exchange headroom during grid replacement (13 Dec 2026)

When the initial grid is replaced, a full FP64 unpack panel and the
occupied right factor can still be pending. Predict their space below
the live exchange cache before borrowing the remaining workspace for
AO values. Scratch is still free to reclaim the entire arena.

Against `7dab449`, four A100 SXM4 80 GB, fresh PBE0 fits through shielding,
ABBA then BAAB, medians. Summing allocation calls over **all** SCF
evaluations exposed a late allocation on calls 8 and 13 respectively.
Both now allocate on call 7, the first fine-grid call; total requested
bytes did not change. The new runs at one and two GPUs had two samples.

| System | Evaluations, 4 GPUs (ms) | 1 GPU (s) | 2 GPUs (s) | 4 GPUs (s) | 2 / 4 GPU speedup |
|---|---:|---:|---:|---:|---:|
| Ala4/pcSseg-2 | 490.50 → 482.65 | 4.203 | 2.251 | 1.308 → 1.286 | 1.87× / 3.27× |
| Ala8/pcSseg-1 | 966.91 → 956.99 | 9.029 | 4.688 | 2.537 → 2.580 | 1.93× / 3.50× |

Evaluations improved in both orders. Ala8 full wall was mixed (+2.4%,
−1.0%): first-order candidate rank creation took 118 ms twice, versus
33 and 59 ms on the reference. All runs used 18 cycles and ten CG steps.
Paired four-GPU energies, tensors and separate parts agreed exactly;
across GPU counts the largest energy, isotropic and component differences
were 7.64e-11 Ha, 0.000658 ppm and 0.001749 ppm. Both peer and NCCL
passed 27 cases.

### 15.31. Damped startup for coarse hybrid predictors (13 Dec 2026)

A full first step with only one DIIS sample raised the commutator
from 0.284 to 0.563 on Ala4 and from 0.306 to 0.667 on Ala8. With
the coarse tensor predictor and occupied solver active, take one eighth
of a large first step from the guess Fock towards the first SCF Fock.
Keep the actual DIIS sample. The occupied solver can now attempt that
step; it must still certify the gap, orthogonality and residual, or
perform a full solve. The precision and grid switches and final
canonical solve are unchanged. Explicit damping, level shift, delayed
extrapolation and restarts bypass this predictor.

Matched `07aba37` → damped startup, fresh fits through the final tensor
on an A100 SXM4 80 GB node. ABBA for one card, two new samples for two
cards, ABBA and BAAB for four. Seconds, medians:

| System | 1 GPU | 2 GPUs | 4 GPUs | 2 / 4 GPU speedup | SCF cycles |
|---|---:|---:|---:|---:|---:|
| Ala4/pcSseg-2 | 4.120 → 3.996 | 2.129 | 1.259 → 1.186 | 1.88× / 3.37× | 18 → 16 |
| Ala8/pcSseg-1 | 8.854 → 8.720 | 4.475 | 2.442 → 2.402 | 1.95× / 3.63× | 18 → 17 |

Four-card time fell 8.0% and 4.9% by order on Ala4, 1.6% and 1.7% on
Ala8. The first advance now took 1.48 and 1.37 ms rather than 16.40
and 12.80 ms. The second still used a dense solve. Both systems took
ten CG steps. The new evaluation and response speedups were 3.84× and
3.68× on Ala4, 3.91× and 3.88× on Ala8. Against the faster single-card
samples, four-card efficiencies were 84.2% and 90.7%. Ala4 still needs
77 ms to reach 90%; setup alone took 159 ms versus 360 ms on one card.

Maximum paired differences on one and four cards were 1.10e-11 Ha,
0.000282 ppm isotropic and 0.000676 ppm per component. Across GPU
counts with the new predictor the maxima were 7.83e-11 Ha, 0.000689 ppm
and 0.001683 ppm respectively. NCCL and peer checks each passed 27 cases.
On two logical ranks, first-cycle termination and explicit convergence
controls gave unchanged energies and densities.

### 15.32. Ordered shell pairs, triangular response and distributing the fit (13 Dec 2026)

Group shells before screening rather than sorting the surviving pairs.
The surviving `(a,b)` lists matched the original stable order exactly
on both peptides (48,020 and 43,203 pairs), empty input and 128 shuffled
variants. The host pass fell from 2.72 to 1.44 and 3.29 to 2.03 ms.

**One GPU.** Each panel of `B Co` contributes only to a prefix of
`BC'` for a lower triangular inverse factor. Keep the same wide inner
dimension, initialize the trailing columns once and skip products with
the known zeros. With a dense spectral factor the full product remains.
In a separate A100 SXM4 80 GB ABBA, `1faa35e` → prefix products:

| PBE0 GIAO | Transform work (GFLOP) | Magnetic J/K (ms) | Full wall (s) |
|---|---:|---:|---:|
| Ala4/pcSseg-2 | 682 → 562 | 730 → 723 | 4.023 → 4.042 |
| Ala8/pcSseg-1 | 4,254 → 2,558 | 1,379 → 1,289 | 8.834 → 8.748 |

The two magnetic calls improved in both systems. Ala4's total wall did
not. Energy was identical and the largest tensor change was 0.000006 ppm.
On RTX 4000 Ada the transform alone fell from 395 to 352 ms and 2,679 to
1,748 ms. Narrowing the inner dimension to 512 or fewer made the smaller
case slower with Ozaki products. Also discarded: overlapping reductions
with narrower magnetic panels on four A100s. Ala8's magnetic J/K slowed
by 19 and 22 ms in the two orders even though the same bytes moved.

**Multiple GPUs.** On an initialized NCCL or RCCL group, broadcast the
inverse factor once and extract cyclic rows on each GPU. The temporary
matrix fits in the same workspace required by the rank doing the
factorization. Keep direct shard copies on peer transport or if vendor
startup is still in progress. This avoids making peer access a global
requirement. In matched four-A100 runs, the three separate inter-device
copies disappeared in every new fit.

Fresh fits through shielding as in §15.31, `1faa35e` → retained changes.
ABBA and BAAB on four cards, two new samples each on one and two:

| System | Fit and core, 4 GPUs (ms) | 1 GPU (s) | 2 GPUs (s) | 4 GPUs (s) | 2 / 4 GPUs vs faster single |
|---|---:|---:|---:|---:|---:|
| Ala4 | 117.51 → 109.38 | 4.003 | 2.188 | 1.216 → 1.224 | 1.82× / 3.25× |
| Ala8 | 177.42 → 164.27 | 8.730 | 4.531 | 2.451 → 2.422 | 1.93× / 3.60× |

Fit times fell in both orders, by 15.1 and 7.7 ms on Ala4, 13.4 and
12.8 ms on Ala8. Ala4's full time moved in opposite directions (33 ms
faster and 10 ms slower); group creation alone varied from 28 to 73 ms.
Ala8's full time fell 39 and 17 ms. The SCF evaluations scaled 3.78×
and 3.91×, response 3.66× and 3.83×, CG and nuclei 3.86× and 3.99×.
The smaller system remains below 90% four-card efficiency.

All four-card energies and shielding components matched exactly. Across
one, two and four cards the maxima were 2.28e-11 Ha, 0.000610 ppm
isotropic and 0.001671 ppm per component, with 16/17 SCF steps and ten
CG steps. Physical NCCL and peer checks each passed 37 cases. HIP was
compile-tested only. A separate A100 `Xsyevd` control gave only 1.37
and 1.26 ms savings from single precision before any FP64 refinement;
the dense solver still uses double precision.

### 15.33. Start independent SCF work at native fit creation (13 Dec 2026)

The guess, grids and host core integrals have enough time to run during
native device setup and fitting. Launch them after Python converts the
shells and checks room on every card. This keeps those steps from waiting
on the other workers for the Python interpreter lock. No change to device
ownership, the grid switch, overlap cutoff or density guess.

Matched against `e88411b` on four A100 SXM4 80 GB GPUs, ABBA then BAAB
on four cards, two new samples each on one and two. Same dense PBE0
fresh-fit timing boundary as §15.32. Medians:

| System | Before native creation, 4 GPUs (ms) | All setup, 4 GPUs (ms) | 1 GPU (s) | 2 GPUs (s) | 4 GPUs (s) |
|---|---:|---:|---:|---:|---:|
| Ala4/pcSseg-2 | 25.89 → 7.89 | 171.08 → 157.70 | 3.960 | 2.166 | 1.207 → 1.204 |
| Ala8/pcSseg-1 | 22.14 → 9.87 | 229.37 → 212.66 | 8.604 | 4.483 | 2.407 → 2.399 |

Setup improved in both orders by 46.0 and 4.2 ms on Ala4, 10.4 and
17.6 ms on Ala8. Do not equate this with a fixed wall saving: the
new four-card Ala4 native creation itself ranged from 23 to 59 ms.
Against the faster single-card samples, two/four-card speedups were
1.82×/3.27× and 1.92×/3.59×. The smaller system is still 110 ms short
of 90% efficiency and the larger 10 ms short on this allocation.

All energies, shielding tensors and dia/para terms matched exactly
at fixed rank count. The cross-count maxima were unchanged from §15.32.
The 37 targeted cases passed on both NCCL and peer transfers. In a
separate four-logical-rank test the initial energy, density and both
grids' weights agreed exactly. Also checked explicit initial density,
prebuilt fits, subclass dispatch and termination before a grid switch.

An isolated four-device allocation control with no retained workspace
rejected a private stream-ordered pool: reserving 6/9 GiB per rank took
322/468 ms versus 8/10 ms with concurrent ordinary allocations. Serial
allocation did not help. These are not whole-calculation timings.

### 15.34. A smaller second predictor solve (13 Dec 2026)

If the damped first update passed the occupied-space certificate, the
next coarse hybrid step can still be too large for the original frame.
For a residual between one and two times the recycle threshold, try one
[Rayleigh–Ritz rotation](https://www-users.cse.umn.edu/~saad/eig_book_2ndEd.pdf)
(§4.3) on the lowest `min(4 nocc, floor(nao/2))` columns. Keep all other
columns. The rotation is a preconditioner, not an orbital truncation.
The full transformed Fock, residual, orthogonality and gap checks, dense
fallback and final canonical solve are unchanged. No extra persistent
storage. A restart, grid or precision switch, explicit damping, level
shift or delayed extrapolation cancels the startup sequence.

Against `a4864e4`, fresh fits through the full tensor on A100 SXM4 80 GB,
one card ABBA, two new samples on two, four cards ABBA then BAAB.
The projected solves used 324 of 1,064 and 453 of 907 columns in all
eight new four-card runs. No occupied solve was rejected.

| PBE0 GIAO | Second advance on 4 (ms) | All advances on 4 (ms) | 1 GPU (s) | 2 GPUs (s) | 4 GPUs (s) |
|---|---:|---:|---:|---:|---:|
| Ala4/pcSseg-2 | 16.41 → 5.54 | 36.95 → 26.78 | 3.988 → 4.005 | 2.133 | 1.208 → 1.200 |
| Ala8/pcSseg-1 | 12.84 → 7.15 | 32.17 → 27.99 | 8.692 → 8.701 | 4.502 | 2.417 → 2.423 |

Total orbital update time improved on one card too, 36.44 → 26.21 and
31.15 → 26.52 ms. Full wall did not consistently improve: four-card
Ala4 gained 34 and 11 ms by order; Ala8 lost 28 and gained 13 ms.
The faster new single-card times give 1.88× and 1.93× on two cards,
3.33× and 3.59× on four, still 89 and 6 ms from 90% efficiency.

SCF/CG iterations stayed 16/10 and 17/10. Maximum paired changes on
one and four cards were 8.19e-12 Ha, 0.000062 ppm isotropic and 0.000182
ppm per component. Across GPU counts the maxima were 3.01e-11 Ha,
0.000588 ppm and 0.001756 ppm, including separate dia/para checks.
Physical NCCL and peer checks each passed 37 cases. Two logical ranks
gave 4.55e-13 Ha and 3.54e-10 density difference on converged alanine.
Intermediate densities need not agree. Stretching the molecule triggered
residual, gap and frontier rejections of the first step; those cases
reverted to the same dense results. HIP was compile-tested only.

### 15.35. Reuse J at the same density (13 Dec 2026)

A change of grid or precision requires another Fock evaluation but
doesn't change the occupied orbitals. Keep the FP64 density-fitted
Coulomb matrix in an idle XC or exchange reference buffer until the
switch. Every orbital update invalidates J. Return the buffer before
storing the incremental reference. Exchange, XC, the energy trace and
convergence checks still run with the new settings. No extra allocation.

Matched against `f129d90`, §15.34 protocol. Counting the first packed
DF contraction on every rank showed exactly two J builds removed per
rank, 18 → 16 for Ala4 and 19 → 17 for Ala8. Both repeat evaluations
still ran. Times include a fresh fit, not process startup or teardown.

| PBE0 | Both rebuilds on 1 (ms) | Both rebuilds on 4 (ms) | 1 GPU (s) | 2 GPUs (s) | 4 GPUs (s) |
|---|---:|---:|---:|---:|---:|
| Ala4/pcSseg-2 | 282.69 → 269.96 | 73.59 → 70.12 | 3.939 → 3.960 | 2.104 | 1.176 → 1.166 |
| Ala8/pcSseg-1 | 514.73 → 501.37 | 131.65 → 127.95 | 8.580 → 8.574 | 4.463 | 2.369 → 2.370 |

Rebuilds improved in both orders on four A100 SXM4 80 GB cards.
Whole wall did not consistently improve. Relative to the faster
new one-card sample, four cards achieved 3.39× and 3.62× (84.7% and
90.4%); two cards 1.88× and 1.92×. The Ala4 shortfall to 90% is
69 ms. Setup alone costs 150 ms vs 358 ms on one card. SCF evaluations
and response scale 3.81× and 3.67× on Ala4, 3.88× and 3.81× on Ala8.

Paired energies, isotropic values and every total, dia and para component
matched exactly at fixed rank count. Across rank counts, maxima were
7.28e-11 Ha, 0.000651 ppm isotropic and 0.001507 ppm per component.
SCF/CG counts stayed 16/10 and 17/10. Physical NCCL and peer checks each
passed 37 cases. The simultaneous-switch, grid-only and precision-only
dense controls matched exactly. Normal COSX alanine runs differed by at
most 1.28e-11 Ha and 7.68e-10 in density. An intentionally early COSX
switch at residual 0.8 is not a reproducible reference: even two runs
of the old build differed by 7.06e-9 Ha after convergence.

Rejected on workstations: retaining low-precision Pulay samples, even
for just one extrapolation while keeping the clean reference, reduced
the first residual but didn't save an iteration. A grid handoff cost
an extra iteration on both peptides. Padding fitting rows to a multiple
of 16 saved only 1.05 and 0.59 ms in isolated four-card rank shapes;
packing the triangular weights alone didn't help. Neither change is used.

### 15.36. Compact three-centre integrals on slow-FP64 GPUs (13 Dec 2026)

For both ordinary and magnetic Coulomb integrals, GPUs with a single/double
throughput ratio of at least 16 now cover 224 Cartesian products per warp
instead of 128 in the compact kernel. This fits d-p-f (180) and d-d-d (216)
in one pass through the primitive and Rys recurrences. The primitive sum
order, angular limits, small-shell path and general fallback are unchanged.

Against `a0eb252`, single Ada workstation profiles in ABBA / BAAB order
gave the following synchronized stage medians (ms). These are **not**
whole shielding times.

| PBE0 | Ordinary integrals, before → after | Magnetic integrals, before → after |
|---|---:|---:|
| Ala4/pcSseg-2 | 1147 → 1021 / 1146 → 1026 | 1632 → 1500 / 1636 → 1507 |
| Ala8/pcSseg-1 | 1317 → 1265 / 1320 → 1265 | 1990 → 1934 / 1991 → 1937 |

Fast-FP64 GPUs retain the four-slot kernel. Forcing seven slots on four
A100 SXM4 80 GB GPUs changed the Ala4 projected magnetic J/K median from
202.58 to 201.87 ms but **increased** Ala8 from 353.81 to 360.02 ms,
losing in both orders on Ala8. One-card Ala8 also regressed. At fixed
card count the converged energies and every shielding component matched
exactly on both peptides. No A100 speedup is claimed for this change.

### 15.37. Check the CPHF equation after prediction (13 Dec 2026)

On four A100s, the CG estimate after refinement was below 1e-7 but
reapplying exchange in FP64 to the returned solution gave **6.62e-7**
on Ala4 and **2.54e-7** on Ala8. A small recurrence residual was not
a reliable measure of the original equation after projecting FP32
exchange into the virtual space.

Stop the TF32 predictor at 1e-4 rather than 1e-5 and recompute the
residual once in FP64 on fast-double GPUs. The FP32 corrections, their
inner stopping criterion, and the final 1e-7 criterion are unchanged.
Both peptides used five predictor steps instead of six, then four
corrections. With the identical right-hand side for each independent
check, the largest relative residual over all field axes fell to
**1.54e-8** and **4.29e-9**, respectively. These checks ran after timing.
This tests the linear system, not the physical accuracy of PBE0.

Against `195d39e`, warm A100 SXM4 80 GB, dense PBE0, fresh fit and
grids. One GPU ABBA, four GPUs ABBA then BAAB, two runs of the new
build on two GPUs. Medians in seconds; speedup uses the faster new
single-GPU run.

| Molecule | 1 GPU | 2 GPUs | 4 GPUs | Speedup 2 / 4 | CPHF on 4, before → after |
|---|---:|---:|---:|---:|---:|
| Ala4/pcSseg-2 | 3.956 | 2.119 | 1.173 | 1.87× / 3.37× | 0.224 → 0.221 |
| Ala8/pcSseg-1 | 8.464 | 4.376 | 2.334 | 1.93× / 3.63× | 0.702 → 0.671 |

Ala8 full wall fell from 8.569 and 2.375 s on one and four cards.
Ala4 gained accuracy, not overall speed: previously 3.923 and 1.168 s.
The entire response scaled 3.70× / 3.81×, while setup scaled only
2.28× / 2.38×. At fixed GPU count energies and diamagnetic terms matched
exactly; the largest change in any shielding component was 0.000188 ppm.
Across GPU counts the new build differed by at most 7.28e-11 Ha,
0.000663 ppm isotropic and 0.001489 ppm per tensor component.

On Ada the default retains FP32 replacement: a separate FP64 check
of the solution found up to 8.31e-7 on Ala4 and 1.46e-7 on Ala8.
With `LOUPDFT_CPHF_F32=0` and `LOUPDFT_CPHF_TF32=1`, the corresponding
solver checks were below 1.49e-8 and 4.47e-9. A second TF32 correction
followed by another explicit check was slower. A blocked triangular
inverse also failed the Ala8 energy comparison (6.32e-10 Ha against
a 1e-10 limit) despite small two-sided matrix residuals. Neither is used.

### 15.38. Three-centre integral scheduling (13 Dec 2026)

Clear only the Cartesian elements used by each low-angular triple, even
when no primitive survives. In the compact warp kernel interleave x, y,
z at each horizontal transfer index instead of dividing by the size of
the shell-dependent table. Each element still has one writer. No change
to primitive screening, quadrature, accumulation order or table size.

Matched `0ce8093` → both changes, RTX 4000 Ada, same process ABBA then
BAAB, medians in ms. These are **integral stages**, not whole fits or
whole shielding calculations.

| System | Ordinary | Magnetic |
|---|---:|---:|
| Ala4/pcSseg-2 | 1026.5 → 1002 | 1505 → 1466.5 |
| Ala8/pcSseg-1 | 1266.5 → 1250 | 1941.5 → 1902.5 |

Both orders improved in each column. Test-density J and projected
magnetic products matched exactly. Separate controls included Cartesian
and spherical orbital f and g shells, auxiliary g, one and three logical
ranks, and both magnetic precisions. A 30-lane partition helped the
raised kernel but lost on ordinary Ala8. Padding the interleaved shared
tables did not justify the increased storage.

On A100 SXM4 80 GB, matched `0ce8093` → `9c62ab6`, the four-card fit
and magnetic J/K both improved in both orders. Full times in seconds
include a fresh fit and grids after device and communicator warm-up.

| System | Fit + core on 4 (ms) | Magnetic J/K on 4 (ms) | Full on 1 | Full on 2 after | Full on 4 |
|---|---:|---:|---:|---:|---:|
| Ala4 | 110.47 → 104.91 | 201.86 → 187.75 | 3.994 → 3.947 | 2.107 | 1.207 → 1.174 |
| Ala8 | 164.22 → 157.22 | 354.99 → 336.45 | 8.631 → 8.555 | 4.416 | 2.385 → 2.361 |

### 15.39. Share primitive products across auxiliary shells (13 Dec 2026)

For compact full-Coulomb fits and London moments on slow-FP64 devices,
compute the orbital primitive products once per pass. The auxiliary
factor still enters every screening decision. Preserve both rounding
orders: using just one set of product centres and distances changed
test-density J by up to 1.5e-12. Neither table survives the integral
pass. The two tables and indices used about 9.1/10.3 MiB per device
for the ordinary integral passes below. They use existing scratch,
limited to 64 MiB and one eighth of the space left after panel allocation.
Smaller workspaces and wide shells use on-demand products.

Matched `9c62ab6` → retained dispatch on RTX 4000 Ada, same integral
stages and order as §15.38. Exact test-density and field products:

| System | Ordinary (ms) | Magnetic (ms) |
|---|---:|---:|
| Ala4 | 999.5 → 851 | 1463 → 1340 |
| Ala8 | 1248.5 → 1040.5 | 1894.5 → 1718 |

A checked-allocation control with 128 primitives per orbital shell
observed one ordinary and two magnetic tables per rank for one fit
and two field calls. With 0.03 GiB arenas, or 460 primitives exceeding
the size cap, no product table was allocated. J and both magnetic
precisions matched the previous build exactly in all three cases on
one and three logical ranks.

Do **not** enable on fast-FP64 GPUs. With the cache active on every
A100, four-card magnetic J/K increased 186.96 → 189.86 ms and
333.20 → 335.50 ms. Both orders lost on both systems. A separate
matched run verified no product offsets were uploaded on A100 with
the retained dispatch. No A100 speedup attributed to the cache.

| PBE0 GIAO | 1 GPU (s) | 2 GPUs (s) | 4 GPUs (s) | 2 / 4 vs faster single | Independent residual on 4 |
|---|---:|---:|---:|---:|---:|
| Ala4/pcSseg-2 | 3.926 | 2.083 | 1.175 | 1.88× / 3.34× | 1.48e-8 |
| Ala8/pcSseg-1 | 8.493 | 4.385 | 2.348 | 1.94× / 3.61× | 4.14e-9 |

ABBA on one, two new samples on two, ABBA then BAAB on four.
Paired energies, isotropic and full shielding tensors including each
separate component matched exactly. Across counts, maximum changes were
3.01e-11 Ha, 0.000588 ppm isotropic and 0.001753 ppm componentwise.
41 NCCL and 41 peer checks passed. Four-card setup scaled 2.19×/2.28×,
SCF evaluations 3.80×/3.91×, response 3.69×/3.80×. Ala4 remains 85 ms
short of 90% four-card efficiency.

### 15.40. Overlap shell screening and reuse grid projections (13 Dec 2026)

For distributed Cholesky fits with at least 128 orbital shells, screen
pairs and order the surviving rows while the GPUs evaluate the metric and
core integrals. A rejected pivot still leaves the spectral path available.
In an isolated three-logical-rank Ala4 fit with a reduced auxiliary basis
on RTX 4000 Ada, the two matched orders saved 4.7 and 4.8 ms. Both the
accepted and deliberately rejected cases gave identical test-density J.

With the full double-precision grid outside the arena, spare arena space
below the exchange cache now keeps the FP32 orbital panels for repeated
density projections. This does not change the precision of the weighted
potential or the reference density. Scratch has priority; there is no
additional device allocation. A disabled or explicitly capped AO cache
disables this extra copy. On two logical ranks with 128 grid chunks, the
full and partial cases used 128 and 66 distinct projection inputs versus
four scratch addresses before. The same wider projection, subsequent
exchange and grid replacement matched with and without caching.

Matched `4db8b4e` → both changes, A100 SXM4 80 GB as in §15.39. Medians
include the allocator stalls. Repeated fine SCF excludes the installation
and first FP64 reference calls, which are included in wall time.

| System | Repeated fine SCF on 4 (ms) | 1 GPU (s) | 2 GPUs after (s) | 4 GPUs (s) | 2 / 4 vs faster new single |
|---|---:|---:|---:|---:|---:|
| Ala4 | 334.82 → 313.78 | 3.904 → 3.931 | 2.102 | 1.224 → 1.166 | 1.87× / 3.37× |
| Ala8 | 707.76 → 678.58 | 8.435 → 8.384 | 4.343 | 2.365 → 2.346 | 1.93× / 3.57× |

All 128/256 fine-grid panels were distinct on four cards, versus eight
addresses before. Cumulative requested device bytes were identical.
Repeated fine SCF improved in both orders. Whole-run Ala8 gained 74 ms
in ABBA but lost 22 ms in BAAB (rank creation 62–65 ms in the two new
samples). On one card Ala4 had no extra panel coverage; the wall increase
there was outside the repeated fine-grid calls except for 2 ms.

All fixed-count energies and shielding components matched exactly.
SCF/CG counts, cross-count maxima and independent response residuals
were unchanged from §15.39. Physical NCCL and peer checks passed 43 each.
The latest four-card times are 75 and 18 ms short of 90% efficiency.

### 15.41. Weight consecutive points together and reuse potential inputs (13 Dec 2026)

The native Becke partition now groups consecutive points for each atom.
A warp can normalize multiple points, still multiplying and summing in
atom order. The mixed-precision potential products read the value and
derivative rows of the FP32 density input directly. Weighting still uses
FP64 orbitals. A double density with a single-precision potential still
uses a compact conversion. No precision, quadrature or cutoff change.

On RTX 4000 Ada the one-card partition of the actual fine grids took
152 → 79 ms (Ala4, 511,216 points) and 845 → 583 ms (Ala8, 988,728).
Both improvements repeated in reverse order. Weights matched exactly
on one and three logical ranks over 16 atom counts from 1 through 128,
including partial tiles, invalid owners and multiple transfer batches.
With two logical ranks on one card and the same orbital bases and grids,
repeated single / incremental PBE calls improved by 2.7–2.8 / 1.9–2.0 ms
and 3.1–3.9 / 3.5–3.6 ms respectively. Smaller alanine cases were mixed.
PBE and r²SCAN, including the double reference, both incremental modes
and cache pressure, matched exactly in the paired controls.

`e7069dc` → both changes, A100 SXM4 80 GB, same protocol as §15.40:

| System | Four-card Becke calls (ms) | 1 GPU (s) | 2 GPUs after (s) | 4 GPUs (s) | 2 / 4 vs faster new single |
|---|---:|---:|---:|---:|---:|
| Ala4 | 5.34 → 3.40 | 3.910 → 3.912 | 2.069 | 1.135 → 1.158 | 1.89× / 3.38× |
| Ala8 | 16.40 → 13.43 | 8.418 → 8.414 | 4.319 | 2.309 → 2.308 | 1.95× / 3.64× |

No A100 whole-workflow speedup established. Ala4's median rank creation
went from 21 to 44 ms, with a 94 ms maximum. Every FP32 projection had
a matching strided potential product. Repeated fine SCF changed by less
than 1 ms on four cards in both systems. Allocation totals, energies and
all shielding components matched at fixed GPU count. The independent
CPHF residuals remained below 1.48e-8 and 4.14e-9; physical NCCL and
peer suites passed 43 each. Ala4 still needs 72 ms for 90% efficiency.

### 15.42. Overlapping the magnetic reduction and simplifying the auxiliary metric (13 Dec 2026)

For distributed shielding the next occupied projection can run while
the previous one is reduced to its raw auxiliary owners. Use two stripes
only when both fit in the planned unpack space and in the remaining
arena on every rank. No larger arena, changed reduction order or new
option. Peer transport and small arenas still use the serial path.

Matched PBE0 GIAO on A100-80GB against `a53664d`, warm libraries and
communicators, fresh fit and grids through the returned tensors, excluding
teardown. Medians in seconds; ABBA and BAAB on four, ABBA on one, two
candidate runs on two. The optimized one-card path is unchanged.

| System | 1 GPU | 2 GPUs | 4 GPUs | Speedup on 4 | Magnetic J/K on 4, before → after (ms) |
|---|---:|---:|---:|---:|---:|
| Ala4 / pcSseg-2 | 3.894 | 2.075 | 1.135 | 3.43× | 189.3 → 185.6 |
| Ala8 / pcSseg-1 | 8.358 | 4.280 | 2.296 | 3.64× | 334.9 → 326.7 |

Magnetic J/K improved in both orders; startup jitter still dominates
the smaller whole-job differences. The four-card traces used 32 rather
than 16 full-width destinations, 40 and 136 stream waits respectively,
and identical products, collective bytes and requested allocations.
Uneven two-rank controls took the overlapped route at 1024 MiB unpack
and the serial route at 16 MiB, including reused and changed orbitals.
Fixed-count energies and total, diamagnetic and paramagnetic tensors
matched exactly; across counts the largest changes were 3.01e-11 Ha,
0.000588 ppm isotropic and 0.001753 ppm per component. Independent
four-card CPHF residuals were below 1.48e-8. Both NCCL and peer passed
43 targeted cases. Fresh 6 GiB allocations via driver virtual memory
saved only 0.33 ms and cost 1.54 ms more to release; retain cudaMalloc.

A separate change **after** these timings skips horizontal transfer
for the constant second centre of `(P 1 | Q)`. On one Ada, full public
metric calls for 1989 and 3865 auxiliary functions fell from 38.2–38.3
to 36.2 ms and 144.5–144.6 to 134.8–136.0 ms across orders. These
are not shielding speedups. Cartesian and spherical controls through
l = 8, including multiple output tiles, gave identical metric and J;
the full-range metric agreed with libcint within 7.4e-13.

### 15.43. Lower storage for auxiliary metric construction (13 Dec 2026)

The dense fit contracts the two sparse spherical axes of the metric
directly, in the same summation order. A device-only Cholesky build
reads just the lower shell blocks. A public metric still computes both
triangles, including when requested after shielding. This removes
`8 ncart_aux naux` bytes of live scratch (35.6 MiB for Ala4, 134.4 MiB
for Ala8). Other phases can still set the arena size. No consistent
speedup in paired public-metric timings on Ada.

With 582 auxiliary functions the regeneration threshold fell from
10,111,968 to 6,917,952 bytes. At 7,098,912 bytes of unpack space
one- and two-rank fits both avoided the host copy; at 6,310,144 bytes
both still retained it. The regenerated metric and J matched the old
build exactly, including the crossover. Separate Cartesian and spherical
controls through l = 8 also matched.

Kept the §15.34 rotation size. On captured second-step Ala4 and Ala8
Fock matrices, shrinking the rotation to twice the occupied count
took 12 and 11 graph sweeps instead of eight, and reduced the certified
gaps to 0.035 and 0.023 Ha. Rotating only a window around the frontier
failed the certificate in every tested window on both molecules.

### 15.44. Small late products in the magnetic response (13 Dec 2026)

Keep the explicit FP64 residual replacement and start its correction in
FP32. When all three residuals are within ten times the original target,
allow TF32 for the **next** product only, reconsidering the decision
after each step. This applies only to the first correction of a TF32
predictor with FP64 replacement, not FP32 replacement, COSX or further
restarts. The inner and outer stopping tests are unchanged.

Matched `7bf8e20` → late products, same fresh-fit PBE0 protocol as §15.42,
on A100 SXM4 80 GB. Seconds, medians. Two runs on two cards, new build
only. Speedups compare against the **faster** new single-card run.

| System | 1 GPU | 2 GPUs | 4 GPUs | Speedup 2 / 4 | CPHF + nuclei, 4 GPUs |
|---|---:|---:|---:|---:|---:|
| Ala4 / pcSseg-2 | 3.893 → 3.731 | 1.988 | 1.192 → 1.122 | 1.87× / 3.32× | 0.225 → 0.172 |
| Ala8 / pcSseg-1 | 8.390 → 7.835 | 4.019 | 2.298 → 2.163 | 1.95× / 3.62× | 0.665 → 0.524 |

Four-card wall fell by 54 and 77 ms across the two orders on Ala4,
and 135 and 155 ms on Ala8. CPHF plus nuclei scaled 3.89× and 3.94×.
Both peptides used seven rather than five tensor products out of nine
CG steps, with one separate double exchange. Independently reapplying
the double operator to each returned solution on one, two and four
cards gave worst relative residuals of 1.59e-8 and 4.54e-9 against a
1e-7 target. At fixed rank count energy and diamagnetic terms matched;
the largest change in any shielding element was 2.92e-7 ppm. Across
counts, maxima were 3.01e-11 Ha, 0.000588 ppm isotropic and 0.001753 ppm
per element. NCCL and peer passed 43 cases each.

On Ada, replaying actual response right-hand sides with FP64 replacement
explicitly enabled cut solver-only times from 4.27 to 4.10 s and from
9.65 to 9.21 s. The slower-device default remains as in §15.37.

### 15.45. Physical scaling and capacity after integrating the Gaussian and periodic engines (13 Dec 2026)

PBE0 GIAO, def2-universal-jkfit, grids 0 → 3, 1e-10 Ha / 1e-7 SCF,
1e-7 CPHF. Four A100 SXM4 80 GB GPUs, distinct ranks with NCCL. Each
measurement creates a new native fit and includes setup, SCF and all nuclear
tensors. No geometry, orbitals or factors carried between measurements.

At `c081173`, the two §15.44 systems took 3.670 / 1.997 / 1.102 s
and 7.822 / 4.104 / 2.167 s on one / two / four cards. On four cards,
ABBA then BAAB against `293f48f` changed medians by +0.6% and −0.7%:
no consistent wall improvement from field scratch reuse and extra fit
pipelining. Fixed-rank energies and all tensor components were identical;
across counts, maxima were 3.01e-11 Ha, 0.000386 ppm isotropic and
0.001429 ppm per component. Reapplying the FP64 response operator gave
relative residuals below 1.59e-8. 35 physical NCCL and 35 peer checks passed.

**Larger bases**, same revision. One sample per placement. Each entry is
seconds / maximum observed GiB on a single participating card. NVML sampled
at 40 ms, including driver, context, communicator and allocator reservations;
not exact allocation maxima or a promise that a smaller card will fit.

| Molecular system | AO / auxiliary | 1 GPU | 2 GPUs | 4 GPUs |
|---|---:|---:|---:|---:|
| Ala4 / pcSseg-3 | 2238 / 1989 | 19.525 / 49.42 | 10.083 / 41.13 | 5.316 / 22.92 |
| Ala8 / pcSseg-2 | 2064 / 3865 | host work planned, not timed | 15.402 / 61.13 | 7.860 / 36.00 |

Every measured fit kept B, SCF and CPHF on device. The number of auxiliary
functions and occupied columns matters: the smaller AO count here needs
**more** memory. For Ala8/pcSseg-2 the one-card planner needs 84.83 GiB
fully resident or 18.66 GiB of host work with a 67.17 GiB arena. For
Ala8/pcSseg-3 (4338 AO), four cards were refused before allocation:
110.25 GiB/rank requested vs 70.73 GiB available after reserves. That is
a planning limit, not a measured OOM. On Ala8/pcSseg-2, two vs four
agreed to 1.28e-11 Ha, 0.000322 ppm isotropic and 0.001600 ppm per element.

**Tight energy comparisons.** Ala4/pcSseg-3 met the 0.001 ppm isotropic
and 0.002 ppm tensor checks but missed the 1e-10 Ha energy gate with
incremental SCF (2.05e-10 Ha vs one card at `single_switch=1e-4`).
On `faca54a`, simply moving the switch to 1e-5 did not fix that: the
spread was 3.26e-10 Ha even though fresh FP64 evaluations on those
converged densities agreed to 1e-11 Ha. For this precision requirement use
`scf_options={"single_switch": None}` with native shielding. That kept
18 cycles on each of one / two / four cards (20.798 / 10.114 / 7.351 s),
with maximum pairwise energy difference 1.19e-11 Ha and tensor difference
vs one card below 0.000393 ppm. These are separate allocations with
variable setup time; do not infer a precision surcharge from their ratios.

**Occupied solver and setup** (`faca54a` vs `c081173`). On four
cards with the §15.44 systems, the primary GPU spent 26.23 → 25.29 ms
and 26.47 → 27.20 ms on orbital advances. In both orders the first
system improved and the second got slower. All 15 and 16 orbital updates
respectively passed the subspace certificate. Full wall medians were
1.071 → 1.070 s and 2.103 → 2.114 s. Sharing the overlap saves a host
integral evaluation when the core is on CPU; the four-card core was on
GPU. None of these changes distribute the final canonical solve.

**Periodic ground state** (`c081173` → `af11c76`), 15 Ha cutoff,
1e-9 Ha and 1e-7 density tolerance. One sample on one and two; four-card
medians over ABBA then BAAB with devices released between calls. Seconds
include creating and closing the system, with SCF only in parentheses.

| System | 1 GPU | 2 GPUs | 4 GPUs before | 4 GPUs after |
|---|---:|---:|---:|---:|
| Si216, Γ, 518 bands | 5.737 (5.259) | 3.733 (3.453) | 3.244 (2.678) | 3.166 (2.693) |
| Si64, 10 irreducible k points | 7.181 (6.781) | 5.466 (5.165) | 4.315 (3.778) | 4.146 (3.780) |

Si64 commit fell from 515 to 347 ms; both orders improved end to end.
The Γ result was order-dependent. Neither showed a repeatable reduction
in iteration time. On four cards the builds agreed exactly on energies,
iteration counts and Hamiltonian applications. Cross-count deviations
were at most 3.06e-11 Ha. The 10 k points still split 2 / 3 / 2 / 3.

### 15.46. Periodic SCF with split bands: Si216 at Γ (13 Dec 2026)

The default band split now overlaps gathering the rotated orbitals with
rotating their Hamiltonian images on NCCL/RCCL. For wide search blocks,
each rank also keeps its columns through both projection passes. This
saves two reductions and an intermediate gather. The passes and
convergence tolerances are unchanged; summation order can change.
`gpu_split_rows=0` disables both optimisations. No change to k-point
ownership or the replicated dense eigensolves.

`tools/mgpu_bench.py` case `si216_gamma`, 518 bands, 15 Ha, SCF
1e-9 Ha / 1e-7 density, A100-SXM4-80GB, NCCL. Seconds to convergence;
parentheses include construction and close. A = `66be54f`, P = paired
rotations only, B = both changes including pairing the search-block
inverse products. Same process, devices released between calls, medians
of four per build (ABBA then BAAB on two, APBBPA then BPAAPB on four).
One GPU is a single B reference. Profiles excluded from timing.

| GPUs | A | P | B | B SCF speedup vs 1 GPU |
|---:|---:|---:|---:|---:|
| 1 | — | — | 5.030 (5.362) | 1.00× |
| 2 | 3.351 (3.620) | — | 3.326 (3.589) | 1.51× |
| 4 | 2.603 (2.942) | 2.584 (2.904) | 2.543 (2.868) | 1.98× |

Four GPUs: 2.3% less SCF time, 2.5% less total time, both orders faster.
All took 12 iterations (19,500 / 19,500 / 19,496 Hamiltonian applications).
On two GPUs the total-time comparison changed sign with order and the
trajectory changed from 12 steps to 11; no reliable wall-time gain there.
Energies differed by at most 6.64e-11 Ha from one GPU and 8.09e-11 Ha
between builds at the same count. Displaced Si8 with 23 bands, real and
complex Γ, agreed with single GPU within 1.88e-10 Ha/Bohr in forces and
7.91e-15 Ha/Bohr³ in stress. The four-GPU B profile recorded 118 paired
gathers and 31 column-local double projections. Dense eigensolves still
took 0.694 s of 2.559 s; the overlapping profile scopes are not additive.

### 15.47. Large periodic cold starts on one and several GPUs (13 Dec 2026)

Large mixed-precision, norm-conserving cold starts now allow TF32 tall
matrix products in the first three loose eigensolves on CUDA (SM 80+).
The test uses the global k-point count: 256+ bands per GPU, or 128+ at
four or more k-points. No smearing, spin polarisation, Hubbard U, CUDA
graphs or warm starts. The predictor stops at eigensolver tolerances
below 1e-3 or a residual above 0.1. The next solve reorthogonalises and
reapplies H. The convergence tail, stopping tests and final Hamiltonian
check retain their precision. Set `LOUPDFT_PW_TF32=0` to opt out.

The mixed tail accumulates each block rotation and the corrections before
storing the result. Complex Ritz problems of orders 256–512 switch from
serial divide-and-conquer to a batched solve at four matrices, not seven.
If the balanced band layout leaves a remainder on only the last rank,
gather the equal prefix in place and broadcast just the remainder.

Rejected: solving large complex Ritz problems in FP32 instead of promoting
them took 7.19 vs 6.28 s for Si64 with ten k-points (59,630 vs 53,780 H
applications). Early TF32 products in small Γ cells could cost an extra
step; displaced Si64 was up to 8% slower. Neither change is enabled.
For 518 bands on four cards, forcing a 129/129/129/131 split to create
an equal prefix gave a 1.24e-10 Ha cross-count spread even without the
predictor on that narrow panel. Keep the 129/130/129/130 split.

`tools/mgpu_bench.py` silicon cells, 15 Ha, 1e-9 Ha / 1e-7 density,
A100-SXM4-80GB. A = `a47fefe`. Medians in seconds for SCF (including
construction and close in parentheses), ABBA then BAAB within a process,
releasing devices between calls. Profiles excluded. The one-card job
also ran both cells with two additional seeds: Γ saved 6–8%, the ten
irreducible k-points saved 14–21% on those starts (single pairs, not
medians). The number of Hamiltonian applications sometimes increased.

| Cell | GPUs | A | B | SCF time saved | Iterations |
|---|---:|---:|---:|---:|---:|
| si216_gamma | 1 | 4.916 (5.074) | 3.813 (3.975) | 22.4% | 11 → 11 |
| si216_gamma | 2 | 3.429 (3.650) | 2.646 (2.844) | 22.8% | 11 → 10 |
| si216_gamma | 4 | 2.734 (3.244) | 2.631 (3.120) | 3.8% | 12 → 12 |
| si64_k | 1 | 6.343 (6.641) | 5.109 (5.438) | 19.5% | 10 → 9 |
| si64_k | 2 | 5.193 (5.401) | 4.063 (4.308) | 21.8% | 10 → 9 |
| si64_k | 4 | 3.883 (4.294) | 3.204 (3.558) | 17.5% | 10 → 10 |

The four-card Γ row was retimed after narrowing the predictor and
restoring the balanced layout. The other rows are paired timings of the
same paths before that last change. Different allocations, not a single
scaling sweep. In the final one/two/four-card profile sweep the maximum
energy spreads were 6.78e-11 Ha (Γ) and 2.94e-11 Ha (ten k-points),
within the 1e-10 Ha gate. SCF step counts matched the paired runs;
Hamiltonian counts on the ten-k-point mesh changed from 52,300 / 55,510
to 52,380 / 53,940 on two / four cards. On displaced Si8 with 25 bands
(real and complex Γ, 6/6/6/7), four cards agreed with one to 9.45e-11
Ha/Bohr in forces and 7.32e-15 Ha/Bohr³ in stress.

Four cards give little additional Γ speed over two here. The four-card
Γ profile still spends 0.696 s in replicated dense eigensolves, 0.447 s
in split Gram products and 0.360 s in split rotations out of 2.696 s.
The two-card run takes two fewer SCF steps.

In tighter Si64 checks (1e-12 Ha / 1e-10 density), displaced Γ with
258 bands, PBE and r²SCAN, and five-k-point PBE with and without
displacements, including four logical ranks, gave maximum differences of
2.67e-11 Ha in energy, 1.56e-11 Ha in occupied levels, 2.63e-10 Ha/Bohr
in forces and 2.99e-14 Ha/Bohr³ in stress against the predictor-off
single-rank reference. At 1e-8 density tolerance, small ideal Si64 Γ on
two logical ranks differed from one by 1.24e-8 Ha/Bohr in forces on both
A and B; A and B agreed exactly at fixed rank count.

### 15.48. Distributing LOBPCG projected solves and reusing owned images (13 Dec 2026)

When a band team shares a k-point, one rank solves each spin channel
of a projected problem. This preserves a common basis at degeneracies.
A two-spin cell can use two eigensolvers concurrently; a single matrix
is not split. Independent k-point pools still diagonalize locally.
Only the retained vectors and required eigenvalues are exchanged, in
one collective. A real problem of order 3b retaining b bands sends 3b²
real coefficients, not a 9b² complex matrix. The mixed tail only needs
vectors; eigenvalues elsewhere are still transferred in FP64.

With full-width conjugate reuse, only the owning rank needs the image
of its new search directions for the next projection. Instead of gathering
two tall images just to add them, add locally and gather the result while
updating X. The projection restores the full image before the Gram
products. Shrinking, locked columns and generalized eigenproblems retain
the regular gathers.

A = `94fffea`, B = shared solves and merged images. Physical A100-SXM4-80GB,
NCCL, same-process ABBA then BAAB, device cache released after each
call. Median SCF seconds (including setup and close in parentheses),
1e-9 Ha / 1e-7 density. The spin case is Si64 Γ, 10 Ha, 153 bands,
two spins, Gaussian width 0.01 Ha. The Si216 Γ case is unchanged from
§15.47. Profiles and single-card references excluded from timings.

| Cell | GPUs | A | B | Time saved | Steps A/B | H applications A/B |
|---|---:|---:|---:|---:|---:|---:|
| si216_gamma | 4 | 2.679 (3.257) | 2.636 (3.142) | 1.6% | 12 / 12 | 19496 / 19496 |
| si216_gamma | 2 | 2.627 (2.872) | 2.566 (2.802) | 2.3% | 10 / 10 | 17146 / 17146 |
| spin | 2 | 1.132 (1.341) | 1.031 (1.211) | 8.9% | 11 / 11 | 12546 / 12546 |

Both orders favored B on all three comparisons. At fixed card count A
and B agreed exactly on energies, final residuals and work counts. Si216 Γ on four cards
shared 44 projected solves and saved 17 full image gathers. Its dense
solves still took 0.702 s on the root (0.708 s before); avoiding duplicate
work does not remove this latency. On two cards, Si64 spin dense time
fell from 0.368 to 0.213 s. Profile sections overlap. Two cards remain
faster than four for Si216 in this allocation.

Maximum B energy spreads including a single-card reference: 6.78e-11 Ha
for Si216 and 1.60e-11 Ha for Si64 spin. Displaced Si8 with 23 bands,
real and complex Γ, one and two spins: the four-rank B vs single A
check gave at most 6.43e-11 Ha/Bohr force and 8.05e-15 Ha/Bohr³ stress
differences. On three logical ranks, a separate odd-width spin test covers
the recipient that owns no eigensolve.

### 15.49. A distributed single-spin Ritz matrix and grouped search projections (13 Dec 2026)

The band team can split one matrix in addition to the per-spin owner
scheme of §15.48. Set `LOUPDFT_MG_RITZ_MIN` to the minimum matrix order.
This uses NVIDIA's optional [cuSOLVERMg Syevd](https://docs.nvidia.com/cuda/cusolver/index.html#cusolvermgsyevd-deprecated)
(single process, 1×G block-cyclic grid; deprecated by NVIDIA). Each rank
extracts its local lower-triangle tiles from the existing upper triangle.
Only retained columns are exchanged, without tile padding. A grid is reused
across precision changes. Work arrays are local to the owning GPU. Two
spins stay concurrent, and k-slices never join a dense team.

The §15.42 transfer-stream pipeline did not pay: on Si216 Γ (2/4 cards)
SCF time changed by −0.1%/+1.0%, on Si64 spin (two cards) by +0.6%.
Dropped that version. Instead use the NMR field-packing approach for the
independent projections of the search metric and Rayleigh–Ritz blocks,
including the mixed tail. Each GEMM writes into a common buffer, with one
sum per group instead of up to six. If space is tight on any rank, use
individual sums. Byte count unchanged; summation order can change.

Matched A100 SXM4 80 GB periodic SCF, same systems and gates as §15.48.
A = b542a950ac, B = grouped sums, owner dense solves. ABBA then BAAB,
median SCF (setup through return in parentheses), seconds. Profiles excluded.

| System | GPUs | A | B | SCF saved | Steps A/B | H applications A/B |
|---|---:|---:|---:|---:|---:|---:|
| si216_gamma | 4 | 2.557 (2.947) | 2.565 (2.972) | -0.3% | 12 / 12 | 19496 / 19496 |
| spin | 2 | 0.924 (1.024) | 0.919 (1.017) | 0.6% | 11 / 11 | 12546 / 12546 |

Si216 Γ made 166 Gram reductions (116 individual + 50 grouped), down
from 275. Si64 spin made 204 (151 + 53), down from 328. Neither case
shows a consistent wall-time change in both orders. Count savings are
not byte savings. Single-card B references: 4.211 s and 1.577 s. Two-card
Si216 Γ B, one reference: 2.525 s. Maximum energy spreads including
one card: 9.721e-11 Ha on Si216 and 1.60e-11 Ha on Si64 spin.

**Distributed dense screen (not a speedup).** With a 1024 cutoff,
Si216 Γ took 10.888 s in one four-card profile. The 26 distributed
solves alone took 8.757 s. The two-card screen reached its time cap;
rerunning only that case on two A100s with the same binary took 9.564 s
SCF (24 solves, 6.748 s). Both converged in 11 steps, with final
orthogonality errors below 8e-15, inside the above energy spread. No
paired timings on this rejected path. Leave it **off** by default.
The mixed predictor follows the host LAPACK small-problem promotion to
double even on the distributed backend. Real and complex 15-band SiO
passed the same two-card gates, including the step-count check;
23-band displaced Si8 on four cards vs one stayed within 2.1e-10
Ha/Bohr on forces and 1e-14 Ha/Bohr³ on stress across the screens.

### 15.50. Fewer warm projected eigensolves in the mixed tail (14 Dec 2026)

Cold mixed real Γ, one spin, no smearing, overlap, Hubbard U or graphs,
`shrink=1`, 128 bands or more. After a local potential update, subtract
the in-block rotation from the residual before preconditioning and carry
the full XᴴHX into the first expanded problem. An apparent convergence
or rounding-floor exit before expansion first rotates, sorts and retests
the block. Keep the usual opening rotation on a full image refresh.
Search weighted residuals above half the target plus two guard bands;
all X columns and the original convergence test remain. No extra wave
buffers. Peak order still 3 nb. `LOUPDFT_PW_COMPACT_RITZ=0` selects
the preceding schedule; `1` permits small eligible blocks. `profile=1`
reports counts by order; Σ order³ is a work proxy, not a time estimate.

Rejected: compacting the loose single-precision phase as well. On Si216
four A100s saw 44 → 39 solves (mean expanded order 1290 → 1220) but
only 0.9% lower SCF time; two A100s took 12 instead of 10 iterations,
2.594 → 3.071 s. Keep the entire predictor unchanged.

Single GPU and logical ranks, no timing. Mean orders cover only expanded
problems. SCF tolerances 1e-9 Ha / 1e-7. Same number of SCF steps and
expanded solves in each pair, |ΔE| ≤ 8.15e-11 Ha.

| Cell / bands | Ranks | Ritz calls | Mean expanded order | Reduction in Σ order³ | H applications |
|---|---:|---:|---:|---:|---:|
| Si64 / 153 | 1 | 47 → 42 | 382 → 376 | 5.4% | 6245 → 6137 |
| Si64 / 153 | 2 | 47 → 42 | 383 → 376 | 5.2% | 6249 → 6145 |
| Si64 / 258 | 3 | 32 → 28 | 585 → 581 | 2.3% | 6474 → 6434 |
| Si216 / 518 | 1 | 43 → 39 | 1316 → 1301 | 3.4% | 19676 → 19444 |

A100-SXM4-80GB, NCCL band split, Si216 Γ (518 bands, 15 Ha), versus
`45a99ab`. Cold ABBA + BAAB per GPU count, four unprofiled samples per
build, median SCF seconds (setup and teardown included in parentheses).
Profiled separately: disabling the schedule in the new binary reproduced
the old energy and application count exactly on both splits.

| GPUs | Old s | New s | SCF saving | SCF steps | Ritz calls | Mean expanded order | Shared Ritz s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2.536 (2.722) | 2.366 (2.557) | 6.7% | 10 → 10 | 38 → 34 | 1304 → 1266 | 0.606 → 0.560 |
| 4 | 2.586 (3.043) | 2.448 (2.861) | 5.3% | 12 → 12 | 44 → 39 | 1290 → 1277 | 0.691 → 0.650 |

The expanded counts stayed 27 and 31. Σ order³ fell by 7.9% and 3.5%.
Single reference samples: 4.163 → 3.311 s (11 → 10 SCF steps); not a
paired speed estimate. Two GPUs still beat four here. Unchanged 1e-10 Ha
one-to-many gate: worst differences 9.73e-11 Ha or less for the old build
and 9.44e-11 Ha or less for the new build. An additional old-vs-new
comparison on **two** GPUs failed that bound at benchmark convergence
(1.069e-10 Ha); at matched tight SCF thresholds 1e-12 Ha / 1e-10 the
difference fell to 4.70e-11 Ha (16 steps each, rebuilt residuals 1.23e-10
and 6.54e-11). Displaced Si8, one old versus four new GPUs, tight SCF:
|ΔE| < 1.5e-14 Ha, max occupied-level, force and stress differences
below 1.3e-11, 1.9e-10 and 1.4e-14 respectively in atomic units.

## 16. Analytic nuclear gradients and geometry optimisation, native Gaussian engine (11 Dec 2026, branch `gto-grad`)

Goal: optimise a molecule at the NMR level (PBE0/pcSseg-2, def2-universal-jkfit, grid level 3; also HF, LDA,
PBE) on the native engine, then compute the shieldings: ORCA's `! PBE0 pcSseg-2 Opt` + NMR as one call.

- RI-JK gradient (`GtoDf::grad_jk`, src/operators/gto_df_grad.cu), exactly the gradient of the energy the SCF
  minimises (same metric pseudo-inverse W, lindep 1e-9, same screening):
    dE = sum G_{mn,P} d(mn|P) - 1/2 sum L_PQ d(P|Q),
    G_P = c_P D - hyb/2 D (B C')_P X^T,  L = c c^T - hyb/2 Y^T Y,  c = W W d,  D = X X^T, X = C sqrt(occ)
  (robust-fit / RI-JK gradient: Weigend, PCCP 4, 4285 (2002); Weigend, Haser, Patzelt, Ahlrichs, CPL 294,
  143 (1998)). Derivative 3c integrals `coulomb_3c_ip` (src/numerics/gto_coulomb.cu): the Rys warp kernel
  with the b tables raised by one, dA = 2 alpha I(a+1, b) - a I(a-1, b) through the horizontal recurrence,
  dB likewise, dC by translational invariance (Helgaker-Jorgensen-Olsen 9.2). Metric derivative by the same
  kernel with a unit s function. Per aux-shell block: Cartesian derivatives, spherical transform, G block by
  GEMMs (Ozaki where enabled), per-function sums into h_ao and h_aux, folded to atoms in Python.
- XC gradient (`GtoGrid::xc_grad`, src/operators/gto_grid_grad.cu): AO values, gradients and Hessians per
  chunk (`eval_ao2`); orbital term -2 sum over AOs on atom A of t^x_m = d_x phi_m (a Q0 + b.Q) + (b.grad)
  d_x phi_m Q0 (a = w vrho, b = 2 w vsigma grad rho), the moving-point term on the point's owner atom, and the
  Becke weight response (Johnson, Gill, Pople, JCP 98, 5612 (1993); Treutler-Ahlrichs adjustment as in
  PySCF's original_becke) per point on the GPU (natm^2 per point, shared-memory atomics). Points keep the
  caller's order through `perm_` (the grid sorts them).
- One-electron terms (hcore derivative, energy-weighted overlap) and nuclear repulsion from PySCF on the CPU
  (loupdft/gto_grad.py). `NativeRKS.nuc_grad()` -> (natm, 3) Eh/Bohr; timings grad_1e / grad_jk / grad_xc.
- loupdft/molecular_opt.py: `NativeCalculator` (ASE), restarting every SCF from the previous orbitals
  (re-orthonormalised in the new overlap) with shielding()'s SCF switches (coarse grid level-3 to 1e-3, FP32
  to 1e-5, conv_tol 1e-10, conv_tol_grad 1e-6; the last cycles and the gradient are FP64); `optimize()` (ASE
  BFGS / LBFGS / FIRE; geomeTRIC not installed), `optimize_many()` (a list of molecules, e.g. protein
  fragments, one GPU context), `optimize_shielding()` (optimisation, then molecular_nmr.shielding on the
  native engine). Basis: PySCF library, else an NWChem file path, else basis_set_exchange (pcSseg-2 is not in
  PySCF's library).
- Checks (murphy / leeloo):
    H2O cc-pVDZ, HF / LDA / PBE / PBE0: |g - g_PySCF DF-RKS| <= 1.2e-8, central FD (h 1e-3) <= 1.5e-7
    H2O PBE0/pcSseg-2: 5.2e-9 vs PySCF, FD 1.5e-7
    alanine pcSseg-2: PBE0 3.9e-8, HF 4.3e-8, PBE 1.2e-7 vs PySCF; FD (h 1e-3) <= 5.8e-7
    caffeine PBE0/pcSseg-2: 1.1e-8 vs PySCF; FD 5.7e-7 at h 2e-3, but 2.2e-6 at 1e-3 and 9.1e-6 at 5e-4
  The FD error growing as h shrinks is noise in the native energy, not the gradient: at a fixed density the
  native J (1251 Eh, caffeine) differs from PySCF's by 3e-9 .. 1.2e-8, not smoothly in the geometry (second
  differences jitter +-1e-8 where PySCF's are constant); K only 2e-10. Not Ozaki (LOUPDFT_OZAKI=0 same), not
  the grid (HF same), not lindep (metric min eigenvalue 1.5e-6), not screening (kPairCut and pair screening
  at 1e-22: identical). So the 3c Rys integrals are accurate to ~1e-11 relative (as the integral test
  states) and J sums that to ~1e-8 Eh. Harmless for optimisation and NMR; open item for the integral kernels
  (Rys roots/weights or table precision) if FD-level smoothness is ever needed.
- Alanine optimisation PBE0/pcSseg-2, BFGS fmax 0.001 eV/A from the MMFF geometry (leeloo, shared GPU):
  native 78 steps, E -323.5208984936, 412 s (SCF 12 -> 4-7 cycles with the restart; mean SCF 3.05 s,
  gradient 2.15 s); PySCF (CPU) 77 steps, E -323.5208984907, 800 s. Geometries: aligned RMSD 1.7e-4 A, max
  3.3e-4 A.
- One SCF (shielding()'s settings, incl. DF build) vs one gradient, PBE0/pcSseg-2, leeloo RTX 4000 Ada,
  GPU shared with another user's light job (1.5 GB, 25-30% before the runs), second of two runs:
    caffeine (24 atoms, nao 644): SCF 7.7 s (DF build 2.1), gradient 6.8 s: 1e 0.19 (CPU), J/K 4.95
      (int3c_ip 3.38, to_sph 0.49, gamma 0.55, bcp 0.36), XC 1.64
    ala4 (43 atoms, nao 1064):    SCF 26.2 s (DF build 7.0), gradient 23.3 s: 1e 0.84, J/K 18.1, XC 4.4
  (11 Dec 2026 ~16:40 CET.) An optimisation step reuses the orbitals, so its SCF is 4-7 cycles: one step is
  about one gradient plus half a cold SCF.
- Merged `main` (`0e6440b`, 11 Dec 2026): updated `GtoDf::grad_jk` for Cholesky `W = L^-1` (`w_` stores `W^T`:
  `BC'` uses `'N', 'T'` with `w_`, matching `giao_jk`) and for `work_host_`, split `B`, and `direct_` memory
  modes (`ala4` runs in `work_host` + split `B` `1652/1989` on a 16 GB RTX A4000); PySCF DF-RKS gradients
  agree to <= 9.3e-9 Eh/Bohr (`pbe0/pcseg-1`, `pbe/cc-pvdz`, `hf/cc-pvdz`).
- `coulomb_3c_ip` one-thread-per-triple small-L kernel (`kSmallLIp = 4`, 85% of triples, 18 I entries/axis via
  in-place HRR, `coulomb_3c_ip_small_kernel`) vs warp-only baseline on `coraline` (RTX A4000 16 GB, `sm_86`,
  PBE0/pcSseg-2, 2 reps; gradient parity <= 9.7e-13 Eh/Bohr):
    caffeine (nao 644):  int3c_ip 3.47/3.49 -> 2.18/2.19 s (1.59x), grad_jk 4.82/4.83 -> 3.52/3.54 s,
                         grad 6.70/6.68 -> 5.41/5.37 s
    ala4 (nao 1064):     int3c_ip 11.19/11.28 -> 6.68/6.70 s (1.68x), grad_jk 17.65/17.76 -> 13.15/13.18 s,
                         grad 22.73/22.92 -> 18.24/18.23 s
- Tests: tests/test_gto_grad.py (FD for HF/LDA/PBE/PBE0, PySCF DF comparisons, coarse/FP32 path, water
  optimisation, Cholesky/eigh W and `work_host`/`host_b`/`direct` modes); with test_gto_integrals and
  test_molecular_nmr 50 passed on `coraline` (`sm_86`); HIP build (`gfx90a,gfx942,gfx1100`) compiles cleanly.
- Crystals: periodic, so the plane-wave code (forces, stress, GIPAW via System.nmr) is the route: an ASE
  cell filter over the plane-wave calculator, then System.nmr. Follow-up.
- Open: remaining `coulomb_3c_ip` warp kernel for `l_a + l_b + l_c >= 5` (`to_sph` / `gamma` / `bcp` also
  ~4 s on ala4); the 1e terms on the CPU; geomeTRIC (internal coordinates) when installed.

## 17. TenXC v3 range-separated fifth-rung engine (11 Dec 2026, merged from `tenxc-v3`)

Opt-in range-separated hybrid + fifth-rung GPU correlation engine (`plans/tenxc-v3.md`, `loupdft/tenxc.py`; zero overhead on default `omega = 0.0` paths):

- **Range-separated Coulomb integrals (`src/numerics/gto_coulomb.{hpp,cu}`, `src/operators/gto_df.{hpp,cu}`):** exact Rys modification (Gill & Adamson, *CPL* 261, 105 (1996); Ahlrichs, *PCCP* 8, 3072 (2006)) supporting $\omega > 0$ (`erf(ωr)/r`), $\omega < 0$ (`erfc(|ω|r)/r`), and $\omega = 0$ (`1/r`, default) across both small-L and warp kernels (`<1e-11` relative vs. PySCF `with_range_coulomb(±0.42)`).
- **Smooth-kernel spectral auxiliary compression (`ldft_gto_build_df_compressed`, `DensityFit(..., compress=1e-6)`):** truncates null eigenmodes of the $C^\infty$-smooth long-range metric $M^{\text{lr}}$, cutting $N_{\text{aux}}^{\text{lr}}$ by 40–42% (`1242 -> 722` on caffeine, `1989 -> 1193` on `ala4`) with `<5e-6 Eh` difference on `lr-dRPA`.
- **Phase 2:** CHG or HJS short-range exchange, or the experimental r²SCAN model with kinetic-energy density and HJS attenuation. The correlation complement is fitted, not exact. The GPU correlation step uses stored dense DF tensors for long-range direct RPA, optional exchange rings and opposite-spin terms. FP32 response products and auxiliary shell pruning are opt-in approximations. No TenXC nuclear forces are provided.
- **Current controls:** `TenXC.screened(mol).kernel()` is a separate experimental closed-shell energy preset, not a new chemistry default. Stored dense fits on the current GPU only. Active-gap quadratures replace the old mapped rules; full double meta-GGA potentials can use a signed τ product with Ozaki off.
- **Evidence:** [TenXC v3, §1](plans/tenxc-v3.md) gives the energy, numerical controls, screened selection and paired timings. §§2–4 retain the previous quadratures. Earlier six-subset Fast scores were frozen-orbital reweightings, not independently converged results. The wall-time ratios in §7 compare different models.
- **Tests:** `tests/test_tenxc_v3.py` covers integrals, XC potentials, density and orbital derivatives, reference states and post-SCF energies. `tests/test_gto_grad.py` covers the limits of analytic nuclear derivatives.

## 18. Asymmetric slab electrostatics: z-dipole correction & 2D Coulomb truncation (12 Dec 2026)

Plane-wave slab electrostatics for asymmetric slabs (e.g. an adsorbate on one side of a metal surface such as Au(111)+CO) and 2D materials, implementing both Neugebauer-Scheffler / Bengtsson z-dipole correction (QE `tefield+dipfield`, `edir=3`) and Sohier-Calandra-Mauri 2D Coulomb truncation (QE `assume_isolated='2D'`), with consistent energy, forces, stress, symmetry filtering, planar electrostatic potential, vacuum levels, and work functions:

- **Feature A — Self-consistent z-dipole correction & external sawtooth field (`src/operators/dipole.{hpp,cu}`):**
  - Neugebauer & Scheffler, *PRB* 46, 16067 (1992); Bengtsson, *PRB* 59, 12301 (1999); QE 7.6 `extfield.f90`, `compute_dip.f90`, `add_efield.f90`, `printpot.f90`.
  - Build-time parameters: `dipole_correction` (default `False`), `dipole_emaxpos` (`"auto"` or float in `[0, 1)`), `dipole_eopreg` (default `0.1`), `dipole_eamp` (default `0.0`, Ha/Bohr). `"auto"` places the turnaround ramp at the midpoint of the largest periodic atomic z-gap and freezes `emaxpos` across `System.set_positions()` moves for smooth PES trajectories; atoms and USPP/PAW augmentation spheres overlapping the jump region are refused.
  - Exact variational formulation: $V_{\text{saw}}(z) = (E_{\text{amp}} - E_{\text{dip}})\,u(z)$ is the exact functional derivative of $E_{\text{dip}} = -E_{\text{amp}}\mu_z + \frac{2\pi}{\Omega}\mu_z^2$ (checked by finite differences to `1e-10`), yielding analytic forces $\mathbf{F}_I^{\text{dip}} = Z_I(E_{\text{amp}} - E_{\text{dip}})\hat{\mathbf{z}}$ (`forces_dipole`) and exact analytic stress (`stress_dipole`, verified against constant-basis FD on NC, USPP, PAW, and nonzero `dipole_eamp` to `1e-6`–`2e-6 Ha/Bohr^3`).
  - Planar-averaged electrostatic potential (`System.planar_potential()`: `z`, `z_frac`, `v_elstat = <V_H + V_loc + V_saw>_xy` excluding $V_{\text{xc}}$, `rho`), vacuum plateaus (`v_vac_low`, `v_vac_high`), work functions (`work_function_low`, `work_function_high`), `vacuum_slope`, and `dipole_jump_charge`; `NaN` for vacuum levels / work functions when `dipole_eamp != 0`.
  - Symmetry filtering (`src/crystal/symmetry.{hpp,cpp}`): restricts both `symmetry_ops` and `invariant_operations` to the closed subgroup fixing $z$ ($W_{22}=+1$, no $z$-mixing, $t_z \equiv 0 \pmod 1$), preserving in-plane slab symmetry such as $C_{3v}$ (`nsym=6`) on Au(111)+CO while keeping symmetric = unsymmetric parity (`< 1e-8 Ha/atom`, `< 1e-7 Ha/Bohr`).
- **Feature B — 2D Coulomb truncation (`src/operators/coulomb_2d.{hpp,cu}`, `src/operators/ewald.{hpp,cpp}`):**
  - Sohier, Calandra & Mauri, *PRB* 96, 075448 (2017); D. E. Parry, *Surf. Sci.* 49, 433 (1975) & 54, 195 (1976); QE 7.6 `Coul_cut_2D.f90`.
  - Replaces $4\pi/G^2$ consistently with $(4\pi/G^2)\,f_{2\text{D}}(\mathbf{G})$, $f_{2\text{D}}(\mathbf{G}) = 1 - (-1)^{m_3} e^{-G_\parallel L_z/2}$, across Hartree (`EffectivePotential`), local pseudopotential (`IonicFields`, using `vloc_sr(0)` at $\mathbf{G}=\mathbf{0}$), LDOS/dielectric screening mixer (`Mixer`), forces (`forces_local`), and 2D stress (`stress_hartree`, `stress_local`, `stress_ewald`, both in-plane `xx, yy, xy` and out-of-plane `zz`).
  - Overflow-safe Parry 2D analytic Ewald sum (`Ewald::compute_2d`, asymptotic expansion for large arguments + exact QE $\mathbf{G}=\mathbf{0}$ energy and stress shift $+\frac{\pi L_z Q^2}{4 A}$), matching independent NumPy Parry `pyref/ewald.py`, $\eta$-invariance, and FD to `1e-12`.
  - Symmetry filtering strips $z$-mixing operations while preserving horizontal mirrors and inversions ($D_{6h}$ graphene, $D_{3d}$ silicene). Vacuum plateaus extracted around $z_c \pm L_z/4$ (strictly avoiding the $z_c \pm L_z/2$ turnaround ramp). Flat 2D plateaus require $L_z > 2(d_{\text{ion}} + 2 d_{\text{tail}})$; for thick metal slabs, dipole correction achieves flat plateaus in smaller cells.
  - `coulomb_truncation="2d"` + `dipole_correction=True` is refused at build time; `coulomb_truncation="2d"` + bare external sawtooth field (`dipole_correction=False, dipole_eamp != 0`) is supported and gated against QE 7.6 and FD.
- **API, ASE & workflows (`include/loupdft.h`, `src/api/`, `loupdft/{system,calculator,elastic,folding,concurrent}.py`):**
  - Full C-API and `System` support across `mixed`/`double`, `real_gamma`, dual grid (`ecut_rho > 4 ecut`), warm restarts (`set_positions`/`adopt`), `direct_min`, `cuda_graphs`, multi-GPU (`k_split`, `band_split`), `folding`, `concurrent`, and `elastic` (rejecting $z$-shearing strains for slab electrostatics).
  - ASE `LoupDFT` calculator accepts `dipole_correction`, `dipole_emaxpos`, `dipole_eopreg`, `dipole_eamp`, `coulomb_truncation`, exposes `get_work_functions()`, `get_vacuum_levels()`, `get_dipole_z()`, `get_planar_potential()` (eV / Å / e·Å), and stores them in `calc.results`.
- **Pre-existing bug fixed (`src/operators/augmentation.cu`):**
  - Mixing norm-conserving and ultrasoft/PAW species (`Al.dojo` + `O.pbe-rrkjus-gipaw-dc.UPF2`) triggered a host heap buffer overflow in `add_density` and `add_forces` because `bec_h` was indexed by `s_id * nat` instead of per-species offsets into packed `us_atoms`. Fixed with exact per-species offsets.
- **Oracle findings against QE 7.6:**
  - *Vacuum XC conventions:* QE's `v_of_rho.f90:453` / `XClib` evaluates `ex(|rho|)` multiplied by signed `rho < 0` on negative vacuum ringing (NLCC and USPP/PAW Fourier augmentation tails) and zeroes PBE gradient corrections for `rho <= 1e-6` or `|grad rho|^2 <= 1e-10`; LoupDFT clamps `rho <= 0 -> 0` and evaluates smooth PBE down to `1e-25`. Verified quantitatively (e.g. `Au(111)+O` PAW LDA at `ecut=14, ecut_rho=84`: predicted `-8.33e-6 Ha` vs measured `-8.37e-6 Ha` 2D-3D shift, dropping `3.7x` at `20/160 Ha`). Direct non-NLCC LDA slabs agree to `< 1e-7 Ha/atom` (`ag111_o_lda`, `h2o_*`, `au111_n_us`, `silicene_nc_lda`, `ag111_o_2d_lda`, `h2o_2d_eamp_lda`; USPP LDA 2D `au111_n_us_2d_lda` direct `1.2e-7/at`, shift `9.0e-8/at`, differential stress `1.0e-8`), and NC PBE differential shifts `(E_slab - E_3D)` agree to `< 1e-7 Ha/atom`.
  - *QE 7.6 `force_ew.f90:101` vs `ewald.f90:94` 2D Ewald overlap:* QE starts `ewald.f90` at `alpha = 2.9` but caps `force_ew.f90` at `alpha <= 1.0`, leaking Gaussian tails across $z = L_z/2$ when $L_z/2 - d_{\text{ion}} < 4\text{ Bohr}$ (`2.38e-4 Ha/Bohr` spurious equal-and-opposite $z$-force on outermost atoms of `Au(111)+CO` at `L_z=36 Bohr`, `1.00e-4` on `H-Si(111)-F` at `L_z=32 Bohr`). LoupDFT's Parry 2D Ewald is $\eta$-independent to `1e-12` with zero overlap; increasing $L_z$ by 4 Bohr reduces QE's artifact below `1e-11 Ha/Bohr`.
- **Cross-method parity, determinism, sanitizer & suite:**
  - 2D Coulomb truncation vs z-dipole correction on asymmetric metal slabs (`Al(111)+O` at `L_z=48`, `Au(111)+CO` at `L_z=56`): forces agree to `2.6e-6` / `5.9e-6 Ha/Bohr`, dipole to `4.0e-5` / `6.7e-5 e*Bohr`, work functions to `3.7` / `6.1 meV`, adsorption energy to `< 1e-4 Ha`.
  - **Asymmetric slab timing vs QE 7.6 (12 Dec 2026, `murphy` 1x RTX 4000 Ada `sm_89` vs `leto` 24-25 physical cores Xeon w7-2595X MKL+MPI):**
    - 4L `(2x2)` Au(111)+CO (NC, 18 atoms, 314 e-, `ecut=22 Ha`, `nbnd=180`, PBE, MV `0.015 Ha`):
      - `3x3x1` 3D PBC (`L_z=38`): QE `20.87 s` (`nsym=6, nk=3`, `-np 24 -nk 3`) vs LoupDFT `19.29 s` (tight `1e-9/1e-7`).
      - `3x3x1` dipole (`L_z=38`): QE `47.69 s` at `-nk 3` / **`22.78 s`** tuned `-np 25 -nk 5` (`conv_thr=1e-8 Ry`, force err `3.60e-6 Ha/Bohr`, **QE disables all crystal symmetry** under `tefield=.true.` -> `nsym=1, nk=5`, no work functions/stress) vs LoupDFT **`19.04 s`** at `1e-8/1e-6` (force err `2.50e-6 Ha/Bohr`, `nsym=6, nk=3`, built-in work functions `5.06 / 4.66 eV`; `21.07 s` at tight `1e-9/1e-7`, force err `8.2e-7`, **< 0.1% dipole overhead** vs 3D).
      - **`6x6x1` dipole (`L_z=38`):** QE **`108.34 s`** (tuned best `-np 24 -nk 6`, `nsym=1, nk=20`; `135.6 s` at `-np 20 -nk 20`) vs LoupDFT **`37.11 s`** (`nsym=6, nk=7`, tight `1e-9/1e-7`, work functions `5.07 / 4.62 eV`) — **2.92x faster** on one 130 W GPU than 24 Xeon cores, driven largely by LoupDFT preserving the $C_{3v}$ in-plane subgroup where QE drops all symmetry.
      - `3x3x1` 2D truncation (`L_z=52`, incl. 2D stress): QE `27.45 s` vs LoupDFT `25.25 s` (tight `1e-9/1e-7`, work functions `5.09 / 4.75 eV`).
    - 4L `(2x2)` Au(111)+O (JTH 1.1 PAW, 17 atoms, 182 e-, `ecut=20/120 Ha`, `nbnd=108`, `3x3x1`):
      - 3D PBC (`L_z=36`): QE `17.60 s` vs LoupDFT `25.08 s` (`1e-9/1e-7`).
      - Dipole (`L_z=36`): QE `35.81 s` at `-nk 3` / **`22.52 s`** tuned `-np 25 -nk 5` (force err `1.63e-5 Ha/Bohr`, `nsym=1, nk=5`) vs LoupDFT **`21.73 s`** at `1e-8/1e-6` (force err `7.23e-6 Ha/Bohr`, `nsym=6, nk=3`, work functions `5.04 / 5.70 eV`; `26.31 s` at `1e-9/1e-7`, force err `4.3e-7`).
      - 2D truncation (`L_z=48`, incl. 2D stress): QE `23.94 s` vs LoupDFT `31.98 s` (`1e-9/1e-7`, work functions `5.06 / 5.73 eV`).
  - **Verification:** 101 new tests (`54` in `tests/test_dipole.py` + `47` in `tests/test_coulomb_2d.py`, 30 QE 7.6 parity cases); full workstation suite **`994 passed, 0 failed, 2 skipped`** on `murphy` (`sm_89`); bitwise identical `--repeat 3` repeatability on `dipole_slab` and `coulomb_2d_slab`; CUDA (`sm_120`, `sm_89`, `sm_86`) and ROCm/HIP (`gfx942`) builds clean; `tools/check_layers.py` passes; `mkdocs build --strict` passes with 0 warnings; CUDA 13 `compute-sanitizer` on `murphy` (`LOUPDFT_ARENA_CHECK=1`, `dipole_slab` & `coulomb_2d_slab`): `memcheck` 0 LoupDFT errors (only internal `cuBLASLt` heuristic lookup notices), `initcheck` 0 errors, `racecheck` 0 hazards (0 errors, 0 warnings), `synccheck` 0 errors.
