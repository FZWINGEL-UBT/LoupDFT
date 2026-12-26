# LoupDFT

A GPU-native plane-wave Kohn-Sham DFT engine (one or several GPUs in one node) paired with a native GPU
molecular Gaussian (GTO) engine, implicit solvation & polarizable QM/MACE coupling, crystal GIPAW /
molecular GIAO / correlated TenXC / Curie pNMR shielding, and molecular and periodic fifth-rung
functionals. [TenXC v11 & v10](docs/tenxc.md) are opt-in models for closed-shell molecular absolute shieldings
and correlated energies, not replacements for periodic or open-shell methods. C++20 and CUDA, built layer by
layer from the blueprint in `Architecture.md.txt`; every operator was checked against an independent
oracle before the layer above used it. `PLAN.md` is the build record: gates, measurements, deviations
from the blueprint and what the oracles taught.

This is research code under construction. Read "What is not built" and [Limitations & Roadmap](docs/limitations.md)
before relying on it.

## What it computes

### Plane-wave periodic DFT & crystal GIPAW NMR

- Norm-conserving pseudopotentials (UPF v2), with or without a non-linear core correction. Ultrasoft and
  PAW data sets (UPF) for energies, forces and stress (LDA and GGA; see "What is not built").
- Exchange-correlation: LDA (PZ81, PW92), PBE and the r2SCAN meta-GGA; kernels are generated (SymPy; r2SCAN
  by a generator that shares the functional's intermediate variables between the energy and its
  derivatives) and agree pointwise with Libxc 7.
- Spin-polarised (collinear) calculations, five smearing schemes, Monkhorst-Pack meshes reduced by the
  crystal's space group (found by the engine).
- Total (free) energy, forces and the stress tensor; D3(BJ) dispersion through simple-dftd3.
- DFT+U in Dudarev's form on an atomic shell of the pseudopotential file (per species, e.g. Fe 3d), with
  norm-conserving, ultrasoft and PAW data sets: Quantum ESPRESSO's "atomic" projectors (S phi) or its
  "ortho-atomic" ones (`hubbard_projectors="ortho-atomic"`: Loewdin-orthogonalised over all atomic
  wavefunctions of all atoms), with forces and stress for both.
- Asymmetric slabs and 2D materials: self-consistent Neugebauer-Scheffler / Bengtsson z-dipole correction
  and optional external sawtooth electric field (`dipole_correction`, `dipole_eamp`), plus 2D Coulomb
  truncation (`coulomb_truncation="2d"`, Sohier-Calandra-Mauri 2017 with Parry 2D analytic Ewald) across
  Hartree, local pseudopotential, Ewald, forces, stress and mixer; automatic slab symmetry filtering,
  planar-averaged electrostatic potential (`System.planar_potential`), vacuum levels and work functions.
- Crystal GIPAW NMR shielding tensors (`System.nmr`, Pickard & Mauri 2001) on NC, US, and PAW
  (`paw_as_gipaw`) sets across 1–4 GPUs.
- Derived workflows in Python: force constants by finite differences, with only the symmetry-inequivalent
  displacements calculated (`loupdft.phonons`); elastic constants from the stress, the three cubic ones
  from one composite strain (`loupdft.elastic`); a cell that is an exact repeat of a smaller one
  calculated as the smaller one at the folded k-points (`loupdft.folding`; `fold=True` in the ASE
  calculator).
- Eigensolvers: three-block LOBPCG (default, with double-precision restart on mixed-tail rank loss),
  two-block Davidson, Chebyshev-filtered subspace iteration, all batched over k-points and spins.
- Several cells at once on one GPU from host threads (`loupdft.concurrent.label`: energy, forces and stress
  of many structures, e.g. training data for interatomic potentials; small cells 1.8 times the throughput
  of one after another). A freed system's device (stream, library handles, memory, FFT plans) is kept for
  the next one, so building a system of a few atoms takes 3 to 6 ms (`loupdft.release_cached_devices()`
  frees them; `LOUPDFT_DEVICE_POOL=0` turns this off).
- Anderson mixing with LDOS preconditioning for metals in long cells (slabs), a dielectric model for
  insulators next to vacuum (its permittivity estimated from the band gap: H-terminated Si(111) slabs of 8
  to 16 bilayers in 13 to 15 SCF steps instead of 26 to 43 or none), or a Kerker filter in bulk insulators.
  For a distorted N × N × N repetition of a conventional FCC cell aligned with the supercell axes,
  `scf(mix_fcc_repeats=N)` fits separate Anderson coefficients for parent-lattice and other
  density Fourier components. All atoms and plane waves enter the SCF. The default is zero. Spin
  polarization, Hubbard occupations, and active LDOS preconditioning use the global fit.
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
  The density and kinetic energy density come from the same transforms (real wavefunctions two to a
  transform, complex ones for the wavefunctions whose weight is not zero), summed in a fixed order (the
  same bits from run to run).
- Warm restarts: when only the atoms move, `System.set_positions` keeps the basis, the wavefunctions and a
  density (and kinetic energy density) extrapolated from the last geometries (optionally the wavefunctions
  too, aligned by polar factors: `restart_waves=1`). When the cell changes a
  little, a new system takes over the old one's converged wavefunctions (`System.adopt`; the ASE
  calculator does it for changes below 0.5%), also when the change lowers the symmetry and the new cell
  needs more k-points (they are in the stars of the old ones).
- Extended-Lagrangian Born-Oppenheimer dynamics (dissipative XL-BOMD): `restart_xl=5` propagates the start
  density along a trajectory instead of extrapolating it, and `restart_xl_steps=3` then accepts each
  geometry after three SCF steps (four eigensolver iterations in the first, two in the second, one in the
  last). The wavefunctions are extrapolated as well. Without a smearing the steps before the last run in
  single precision and the last in double precision. Where the GPU's double precision is slow, H is applied
  to the moved wavefunctions in single precision (the accepted state's band energy then comes from the
  wavefunctions, not the eigenvalues), and the forces take their projector products in single precision.
  A start that went astray converges and restarts the history. RMM-DIIS for the single-precision steps
  (`restart_xl_rmm=2`) is opt-in: faster on Si64, but it heated hot SiO2. NVE on an RTX 4000 Ada: Si64
  0.12 s per 2 fs step against 0.57 s, metallic Li54 0.28 s against 0.68 s, both with an energy drift within
  0.1 meV/atom/ps; beta-cristobalite SiO2 at 1160 K 0.053 s per 1 fs step against 0.265 s, +0.6 against
  -0.08 meV/atom/ps.
- Optional starting guesses for a cold start (`start_guess`: low plane waves, atomic orbitals, or both
  with a Ritz step); off by default, because which helps depends on the material.
- A Python wrapper (`loupdft.System`) and an ASE calculator (`loupdft.calculator.LoupDFT`) that keeps its
  system along a relaxation or a trajectory and computes forces and stress only when asked.

### Molecular GTO, solvation, QM/MACE, GIAO / pNMR & TenXC

- **Native molecular GTO engine (`loupdft.gto_scf`, `loupdft.molecular_opt`):** GPU-native closed-shell
  (`NativeRKS`, 1–4 GPUs) and open-shell (`NativeUKS`, single GPU) SCF for HF, LDA, PBE, PBE0, `r2SCAN`,
  `r2SCAN0`, `r2SCAN50`, and Dobson current-dependent `c-` variants; dense density fitting, sparse local
  density fitting (`LDF`), and GPU seminumerical exchange (`COSX`); device-resident SCF by default;
  analytic nuclear gradients (`nuc_grad`, single-GPU dense DF, HF/LDA/PBE/PBE0, closed- and open-shell) and
  ASE geometry optimization (`NativeCalculator`, `optimize`, `optimize_shielding`).
- **Implicit solvation, polarizable embedding & QM/MACE (`loupdft.solvation`, `loupdft.qmml`):** Unified GPU
  1e external-potential Rys engine (`include/loupdft_solv.h`), SwIG C-PCM / COSMO / IEF-PCM / SS(V)PE / SMD
  (with smooth analytical CDS SASA), $O(N)$ ddCOSMO / ddPCM, Lagrange charge-constrained RI far-field
  splitting, variational Thole polarizable embedding (`mol_ids`), local Gaussian Pauli walls, and pure-MIT
  cross-engine `MACE-POLAR-1-M/-L` coupling (lazily imported `loupmd`): Mode A explicit-solvent snapshot
  GIAO/pNMR (`SnapshotNMRPipeline`, Levels 0–3B) and Mode B live coupled QM/ML-MD (`CoupledQMMLMD`,
  Velocity-Verlet NVE and BAOAB Langevin NVT).
- **Molecular GIAO, hyperfine & Curie pNMR (`loupdft.molecular_nmr`, `loupdft.tenxc_nmr*`):** GPU-native
  closed- and open-shell GIAO CPHF shielding (`pbe0`, `r2scan`, `c-r2scan0` Dobson current kernels,
  solvated/embedded GIAO with exact gauge-origin invariance, multi-GPU GPU-CPHF for closed-shell RKS),
  Fermi-contact and traceless spin-dipole hyperfine coupling (`hyperfine_coupling`), Curie pNMR
  (`pnmr_shielding`), and analytic GPU correlated GIAO-TenXC NMR (`TenXC.giao_shielding(correlated=True)`,
  $\kappa$-regularized SR-MP2, solvated/embedded correlated NMR, and open-shell UKS correlated hyperfine &
  Curie pNMR).
- **Molecular TenXC v11 & v10** (`xc="tenxc-v11"`, `TenXCV7.v10`): one GPU, all-electron closed shells
  in vacuum, common Coulomb fit, direct RPA and opposite-spin log rings; `v11` adds two-level GIAO
  shielding with fast numerics and a shared H-lean grid, and `v10` supports opt-in `fast=True`.
  [Run water](https://fzwingel-ubt.github.io/LoupDFT/quickstart/#tenxc-v10-water)
  or [view the NS372 benchmarks](https://fzwingel-ubt.github.io/LoupDFT/benchmarks/#tenxc-v10-basis-comparison).
- **Molecular and periodic TenXC** (`loupdft.tenxc_v7*`, `System.tenxc_v7`, `TenXC.v6`, legacy `v4`/`v5`):
  - *Molecular `TenXCV7.v8` and `TenXCV7.v8_tm`*: closed- and open-shell energies, correlated
    GIAO for closed shells, and analytic nuclear gradients within the [supported scope](docs/limitations.md).
  - *Molecular `TenXCV7.v7_1` & `TenXCV7.v7_1_tm`* (`loupdft/tenxc_v7.py`, `tenxc_v7_nmr.py`, `tenxc_v7_grad.py`):
    strictly-$O(N^3)/O(N^4)$ three-range cusp-free fifth-rung functional (exact 3D-UEG-matched SR-r2SCAN,
    `Iso-PGG` LR-ph-Dyson with neutral-$X(i\omega)$ rALDA floor, $\sigma^2=4.0$ `OS-MP2_diff` default `v7_1`
    locked to `a_sr=0.35, omega_x=0.40` or zero-$\sigma^2$ `MR-OS-Ring` `v7_1_tm`, automatic $O(N^3)$ AO-LS-THC
    at $N_{\mathrm{AO}} \ge 1000$, native GPU analytic GIAO NMR including 3d-TM metal shifts, and analytic
    Tier-1/Tier-2 nuclear gradients).
  - *Periodic `System.tenxc_v7()` & `System.tenxc_v7_tm()`* (`loupdft/periodic_tenxc_v7.py`): zero-DDH-loop
    `SEX-1shot` ($W_0 = W[\mathrm{r}^2\mathrm{SCAN}]$, 0.35 eV 8-insulator gap MAE, exact 0.00 eV metallic
    safeguards), pure LR-only Bloch-ISDF `Full-PGG` / exact-FFT `PGG+UEG(c_s=1.0)` with uniform `nspin=1/2`
    neutral-$X(i\omega)$ rALDA floor, exact resummed metallic `rSE(∞)`, and optional zero-$\sigma^2$ periodic
    `MR-OS-Ring` (unresummed $\sigma^2=4.0$ MP2 intentionally excluded from periodic solids).
  - *`TenXC v6` & legacy `v4`/`v5`* (`loupdft.tenxc`, `loupdft.tenxc_grad`, `System.tenxc_v5`/`tenxc_v6`):
    beyond-dRPA `AC-SOSEX`/`AXK`, OV-BOMP AO-LS-THC (`4.5×–8.7×`), periodic Bloch-ISDF (`21×–81×`) & fused
    G-space (`8.7×–17.8×`), dense-RI analytic nuclear gradients (`RKS`/`UKS`), and legacy `v4`/`v5` DDH/pNMR.

## How it was checked

| What | Against | Agreement |
| --- | --- | --- |
| FFTs, reductions | NumPy | 1e-13 |
| Ewald energy, forces, stress | Madelung constants, an independent sum | 1e-12 |
| Hartree, local potential, ionic fields | NumPy reference on frozen densities | 1e-11 |
| LDA, PBE, r2SCAN kernels | Libxc 7 (through PySCF), 200000 points each | 1e-11 (r2SCAN 1e-10) |
| `H psi`, density, kinetic energy density | explicit dense plane-wave matrices | 1e-11 |
| Fixed-potential eigenvalues | dense diagonalisation | 1e-10 Ha |
| SCF free energy, 15 systems | Quantum ESPRESSO 7.6 | 2e-9 to 2.7e-8 Ha/atom |
| Forces and stress (LDA, PBE) | finite differences; Quantum ESPRESSO | 1e-6; stress 3e-9 Ha/Bohr^3 |
| r2SCAN forces and stress | finite differences (Richardson for forces) | 1e-7 Ha/Bohr, 1e-6 Ha/Bohr^3 |
| DFT+U energy, forces, stress (Fe 3d, F 2p) | Quantum ESPRESSO 7.6; finite differences | 2e-8 Ha/atom, 1e-8 Ha/Bohr, 4e-9 Ha/Bohr^3 |
| DFT+U with ultrasoft and PAW data sets (Au 5d, Fe 3d) | Quantum ESPRESSO 7.6; finite differences | 4e-8 Ha, 3e-8 Ha/Bohr, 5e-8 Ha/Bohr^3 |
| DFT+U, ortho-atomic projectors (NC, ultrasoft, PAW) | Quantum ESPRESSO 7.6; finite differences | 4e-8 Ha, 8e-8 Ha/Bohr, 5e-8 Ha/Bohr^3 |
| With symmetry against without | the same engine | 1e-8 Ha/atom, 1e-7 Ha/Bohr |
| Mixed against double precision | the same engine | 1e-8 eV/atom, 1e-6 eV/A |
| Slab z-dipole correction & external field | Quantum ESPRESSO 7.6 (`tefield+dipfield`, `.ef1`); FD | 1e-7 Ha/atom (direct LDA & PBE shift), 1e-6 Ha/Bohr, 1e-6 Ha/Bohr^3, `.ef1` < 1e-5 eV |
| 2D Coulomb truncation (`coulomb_truncation="2d"`) | Quantum ESPRESSO 7.6 (`assume_isolated='2D'`); Parry `pyref`; FD | 1e-7 Ha/atom (direct LDA & NC PBE shift), Ewald 1e-12, stress 1e-6 (shift 4e-8) |
| Crystal GIPAW NMR (NC, US, PAW) | `pyref/nmr.py`; QE-GIPAW 7.5 | 1e-3–1e-2 ppm (NC/US/PAW) |
| Molecular `NativeRKS`/`NativeUKS` SCF, gradients & GIAO/pNMR | PySCF DF-RKS/UKS, ORCA, FD, +178 Bohr gauge shift | 1e-8 Ha, 1e-7 Ha/Bohr, <= 1e-3 ppm, gauge < 1e-8 ppm |
| Implicit solvation (SwIG PCM/SMD, ddCOSMO/ddPCM) & Thole PE | PySCF `libcint`/PCM/ddCOSMO, Born limits, FD, gauge shift | FD grad < 1e-7 Ha/Bohr, gauge < 1e-8 ppm |
| Correlated GIAO-TenXC NMR (RKS, $\kappa>0$, solvated, UKS pNMR) | Complex/real FD oracles, +178 Bohr shift, GIAO-CCSD(T) | FD < 1e-3 ppm / < 1e-4 MHz, gauge < 2e-5 ppm; `pcSseg-2` MAE 4.67 ppm (17 nuclei, 12 mols) |
| Periodic `TenXC v5` (G-space LR-dRPA, `nspin=2`, rVV10, DDH) | Legacy plasmon parity, `nspin=1/2` parity, Hankel rVV10, 30-solid panel | Plasmon < 5e-7 Ha, `nspin` < 5e-6 Ha; 4-cathode battery MAE 0.11 V |
| Molecular & Periodic `TenXC v7.1` + `v6` (`v7_1`, `v7_1_tm`, `System.tenxc_v7`) | 3D UEG exact quadrature, 4-pt complex FF NMR, +100 Bohr gauge, central FD grads, `DF-CCSD(T)` Ni(II), `GIAO-CCSD(T)` Main-16, Team 4/5 solids | UEG `4.3e-16`, NMR FF `< 1e-4 ppm` (`HF 19F 1.3e-6`), gauge `< 1e-6 ppm`, grads `< 1e-7 Ha/Bohr`, Main-16 NMR `4.57 ppm`, `TM5 2.64` (`TM4 0.96`), `Ni(II) TZ4 1.20` (`v7_1_tm`), 8-solid gaps `0.35 eV`; `100/100` PASS on `sm_89` |

r2SCAN: seven stored references from Quantum ESPRESSO 7.5 built with Libxc (same pseudopotentials, no core
correction) agree to 7e-9 Ha/atom and 2e-8 Ha/Bohr; the kernel is checked against Libxc, the operators
against the NumPy reference, and forces and stress against finite differences of the engine's own energy.
With a core-corrected pseudopotential the two codes follow different conventions (see below).

## Speed

Measured on one RTX 4000 Ada (20 GB), SCF to 1e-9 Ha/atom from a cold start (see `PLAN.md`, section 9):

| System | PBE | r2SCAN |
| --- | ---: | ---: |
| Si, 64 atoms, Gamma point, 153 bands, 23.6k plane waves | 0.78 s | 0.90 s |
| Si, 216 atoms, Gamma point, 518 bands, 79.5k plane waves | 9.8 s | 10.2 s |
| LiF, 64 atoms, 30 Ha cutoff | 1.18 s | 1.50 s |
| Li, 54 atoms (metal) | 0.72 s | |
| Si, 8 atoms, 3x3x3 mesh with symmetry | | 0.30 s |
| Si, 2 atoms, 8x8x8 mesh (29 k-points) | | 0.10 s |

(Medians of five starts, 29 Nov 2026, `6afb0ce`'s defaults.) On one A100 (SXM4, 40 GB) against Quantum
ESPRESSO 7.6's GPU build, at equal force accuracy and with the fastest settings found for each code: the
SCF 3.1 times as fast on Si64 PBE, 2.5 on LiF64, 3.5 on Li54 and 1.9 on Si216 (whole calls with setup,
forces and stress 3.6, 3.1, 4.0 and 2.2; `PLAN.md`, section 9). On an asymmetric 4L (2×2) Au(111)+CO slab
(6×6×1 k-mesh, dipole correction), one RTX 4000 Ada finishes in 37.11 s vs 108.34 s for tuned QE 7.6 on 24
Xeon cores (2.92× faster while preserving $C_{3v}$ symmetry; `PLAN.md`, section 18). Against QE 7.5 on 16
cores of a desktop CPU (Core Ultra 7 270K Plus, optimised BLAS, Gamma-point mode) an earlier build was about
twice as fast on the 64-atom cells and on 216 atoms, slower on eight.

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
pytest, ASE, spglib, SymPy and, for molecular GTO/NMR/TenXC, Libxc, dispersion, and QM/MACE coupling,
PySCF (plus `basis_set_exchange`), `dftd3`, and optionally `loupmd` (lazily imported by `loupdft.qmml`).

    tools/build.sh                       # libloupdft.so for sm_120 into ~/build/loupdft
    CUDA_ARCH=sm_89 tools/build.sh       # another GPU generation
    tools/collect_pseudos.sh             # copies the test pseudopotentials into ~/loupdft_pseudo
    tools/t.sh tests/                    # builds, then runs the suite

AMD GPUs (ROCm 7.2 or newer). **Hardware validation pending:** the HIP build compiles and links cleanly and
`tools/package_rocm_nmr.sh` bundles an MI210 verification archive (`loupdft_solv_nmr_rocm.zip`), but
end-to-end numerical parity on AMD hardware remains pending (see [known limitations](docs/limitations.md)
and `PLAN.md` section 13):

    tools/build_hip.sh                   # gfx90a + gfx942 + gfx1100 into ~/build/loupdft/gfx90a-gfx942-gfx1100
    HIP_ARCH=gfx942 tools/build_hip.sh   # one target (MI300)
    tools/package_rocm_nmr.sh --arch gfx90a  # build, ldd -r, spill audit, bundle loupdft_solv_nmr_rocm.zip

The engine names vendor libraries only in `src/core/gpu_api.hpp` (runtime, BLAS, FFT, lane exchanges)
and `src/numerics/dense_solver_{cuda,rocm}.cu` (cuSOLVER / rocSOLVER).

`tools/t.sh` runs pytest through this machine's GPU reservation queue (`tools/gpu.sh`); elsewhere run
pytest directly with `LOUPDFT_LIB` pointing at the library. Tests against Quantum ESPRESSO need `pw.x`
(`LOUPDFT_PW`); they are skipped without it.

## Use

For a molecule, [install the native CUDA build and basis packages](https://fzwingel-ubt.github.io/LoupDFT/install/#tenxc-v10-setup).
Call `loupdft.molecular_nmr.shielding(symbols, positions, xc="tenxc-v11", device="native")`
for fast two-level absolute shieldings, or `xc="tenxc-v10"` (optionally `fast=True` or `basis="pcSseg-3"`)
for uniform-basis shieldings and correlated energies (`return_mf=True`), with positions in Å.
A [per-atom basis list](https://fzwingel-ubt.github.io/LoupDFT/guide/nmr/#mixed-basis-for-protons)
is opt-in only: putting `pcSseg-3` on H alone changes every site's response and can worsen heavy-site
errors. There is no automatic switch. `TenXCV7.v10(mol)` keeps the molecule's basis. Plain
`xc="tenxc"` still selects v4; the default functional remains PBE0.

For a periodic calculation:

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

### One calculation on several GPUs

Pass `gpus="0,1"` to `System` and inspect `s.gpu_layout` for the communication backend and
each GPU's share of the work. For a mesh, count **irreducible** k-points: each GPU needs at least
one. With just one k-point the engine splits the bands instead and keeps the full wavefunctions
on each GPU. Adding GPUs in this mode does not pool their memory. A Γ point in a larger mesh
uses complex wavefunctions even when it is the only point assigned to its GPU.

For crystal NMR, pass `nmr=1` when building the system, converge `s.scf()`, then call `s.nmr()`.
A real Γ ground state is expanded for the response. With one k-point the GPUs share the zero-shift
response, then take independent shifts: three with time reversal and six without it. A mesh instead
divides the k-points. These paths require a closed-shell insulator with GIPAW data. Reuse the same
`System` for repeated responses: all ranks share its host projector tables, even when
`table_cache=0` requests a fresh build for each call.

Start with three GPUs for Γ. On 27-atom quartz the repeated response took 86.7 ms on three
A100s and 85.2 ms on four, excluding SCF. The default `System(..., nmr=1, nmr_eig=1)` corrects
each shifted occupied subspace on its own GPU, checks the residual in double precision and
falls back to LOBPCG (`nmr_eig=0`). With one k-point, time reversal and at least three GPUs,
`nmr_eig=2` can split the first correction across all ranks. This cost more than it saved in
the quartz comparison. Check `s.nmr()["work"]` in rank order: `zero_rhs` counts velocity
columns, `shifted_k` nonzero (k,q) pairs, `eig_rhs` correction columns and `eig_newton` accepted
shifted solves.

Recompute earlier Γ-containing NMR results for species with nonlocal p projectors. The
velocity at zero momentum was missing a finite contribution, which could give a spurious
`1/q²` dependence in the shape correction. Reducing `cg_tol` alone cannot fix those results.

For closed-shell molecular SCF, `NativeRKS(..., gpus=[0, 1], fit_method="dense", k_method="df")`
distributes the density fit; `mf.fit.gpu_layout` reports placement after the build.
On **one or more GPUs**, an in-core dense fit keeps the density,
Fock matrix, DIIS history and orbitals on device by default. Check
`mf.resident_scf` after `kernel()`. Set `LOUPDFT_GTO_RESIDENT_SCF=0`
to keep iteration matrices on the host instead. A Python density hook,
local exchange or `LOUPDFT_GTO_GPU_EIGH=0` also selects the host loop.

For multi-GPU `NativeRKS` GIAO shielding (not v10), pass `device="native", scf_options={"gpus": [0, 1]}`
to `loupdft.molecular_nmr.shielding`. With in-core hybrid calculations the
three field directions use GPU conjugate gradients by default on multiple
GPUs and with resident SCF on one GPU. Set `LOUPDFT_GTO_GPU_CPHF=0` to use
host iterations, or `1` to request device iterations independently of SCF.
Check `parts["timings"]["cphf_gpu"]` from `giao_shielding(mf, return_parts=True)`.

On four A100 SXM4 80 GB GPUs (`PLAN.md` §15.45, revision `c081173`), dense PBE0 shielding took
**1.102 s** for `Ala4/pcSseg-2` (3.670 s on 1 GPU, 1.997 s on 2) and **2.167 s** for `Ala8/pcSseg-1`
(7.822 s on 1 GPU, 4.104 s on 2). On larger bases, `Ala4/pcSseg-3` (2238 AO) ran in 19.525 / 10.083 /
5.316 s on 1 / 2 / 4 cards (22.92 GiB/card peak on 4 GPUs), and `Ala8/pcSseg-2` (2064 AO, 3865 aux) ran in
15.402 / 7.860 s on 2 / 4 cards (36.00 GiB/card peak on 4 GPUs; 1 card plans host work). `Ala8/pcSseg-3`
(4338 AO) is cleanly refused before allocation on 4× 80 GB GPUs (110.25 GiB/rank requested vs 70.73 GiB
available after reserves). For strict `< 1e-10 Ha` cross-rank energy parity on large basis sets such as
`Ala4/pcSseg-3`, pass `scf_options={"single_switch": None}` (1.19e-11 Ha max pairwise spread across 1/2/4
GPUs). Each measurement builds a fresh fit and grids and runs SCF through the final shielding tensor in a
warm process; first-use device and communicator costs are extra. See `PLAN.md` §§15.21–15.45 for medians,
accuracy, and capacity details.

The FP32 exchange and grid orbital caches use otherwise idle workspace
when possible. This avoided separate allocations totaling 9.08 and
12.76 GiB across the four GPUs. Other work can reclaim the space
without changing exchange or grid precision.

Eligible in-core NMR fits no longer download the full auxiliary metric
during setup. Reading `mf.fit.metric` still returns the full matrix;
the first access computes and caches it if needed.

Distributed NMR can retain the magnetic three-centre integrals from
eligible Cholesky fits with `LOUPDFT_GTO_FUSE_GIAO=1`. This is off by
default: it saved little time and required about 9 GiB extra per GPU on
Ala4. If any rank lacks space, the integrals are recomputed as usual.

Large native hybrid calculations use a short tensor-core predictor on
eligible NVIDIA GPUs. With guarded occupied solves, the predictor damps
a large first coarse step before the DIIS history has a second sample.
`LOUPDFT_GTO_SCF_TF32=0` disables the predictor for the coarse
SCF stage; `LOUPDFT_CPHF_TF32=0` disables it for the response. Neither
changes the convergence thresholds. Set `LOUPDFT_GTO_RECYCLE=0` to request
full diagonalization at every step instead of guarded occupied solves.

The response solver recomputes the residual after the TF32 predictor.
On GPUs with fast double precision it uses FP64 for that exchange.
After FP64 replacement, a TF32-enabled solve can also use tensor cores
for late correction products when all three relative residuals fall
below ten times the requested tolerance. `LOUPDFT_CPHF_TF32=0` disables
both uses. On slow-FP64 GPUs the default FP32 exchange can leave a larger residual
than the CG estimate. Use `LOUPDFT_CPHF_F32=0` for FP64 exchange in
the right-hand side and residual, and `LOUPDFT_CPHF_TF32=1` alongside
it to keep the TF32 predictor on supported NVIDIA GPUs.

Set `LOUPDFT_NCCL=1` to require NCCL (RCCL on AMD) or `LOUPDFT_NCCL=0` to use peer copies.
For repeated calculations, release the previous system or fit and keep the same GPU
order in the same process. LoupDFT keeps at most one idle communicator group by
default. Live systems never share it. `loupdft.release_cached_devices()` frees it
along with idle devices. Set `LOUPDFT_DEVICE_POOL=0` before startup to disable both caches.

Molecular fits can overlap new communicator setup with integral work. The benchmarks
below explicitly clear caches between solves, so they measure fresh groups, not reuse.
Measure the actual system: setup and communication can outweigh the savings. For example:

    PYTHONPATH="$PWD:$PWD/tests" python tools/mgpu_bench.py run.json --gpus 1,2,4 --cases si216_gamma,si64_k,quartz_nmr
    PYTHONPATH="$PWD:$PWD/tests" python tools/mgpu_bench.py nmr.json --gpus 1,2,3 --cases quartz_gamma_nmr,quartz_nmr

    PYTHONPATH="$PWD:$PWD/tests" python tools/mgpu_bench.py molecular.json --gpus 1,2,4 --cases ala4_df

See `PLAN.md` §§15.4–15.45 for measurements and accuracy checks, including repeated solves,
resident SCF, dense exact exchange, and large-basis scaling on one to four GPUs.

### Cold r²SCAN starts on displaced Si216

For a 3 × 3 × 3 repeat of the conventional eight-atom diamond cell, the following settings
reduced the cold SCF from 15 to 13 iterations on two independently displaced geometries.
The comparison used 15 Ha, Γ sampling, 518 bands, mixed precision and disabled symmetry.

```python
result = silicon216_system.scf(
    mix_kerker_q0=0.65, mix_alpha=0.9,
    fp32_until=0.003, eig_tol_factor=0.18, mix_fcc_repeats=3,
    scf_rtol=1e-9, scf_etol=1e-11,
)
```

On Trillian's RTX A4000, median times including setup, forces and stress fell from 29.59 to
25.24 s and from 28.52 to 25.39 s. With global mixing, the same precision and eigensolver
schedule took 14 iterations on both cells. On a third displaced Si216 geometry, both versions
of that schedule took 14 iterations. On smaller LiF cells the FCC fit increased the count.

On displaced Si64, `mix_kerker_q0=0.65` and `mix_alpha=0.9` reduced 27 iterations to 14; on Si8
they increased 21 to 36, so choose screening settings for the cell size being run. For 108³
grids, `LDFT_FFT108_COOP=2` enables cooperative local 108-point x transforms and `3` also uses
the shared-memory FP32 y–z plane transform when supported (`tests/test_gamma_real.py::test_the_cooperative_fft_on_the_108_cubed_grid`).

## Layout

| Layer | Folder | Holds |
| --- | --- | --- |
| L0 | `src/core` | device arena, NCCL/RCCL/peer communicators, error checks, `parallel_for` and reductions |
| L1 | `src/numerics` | FFTs, batched matrix products and factorisations, radial tables, special functions, GTO 1e/Coulomb/Rys |
| L2 | `src/crystal` | lattice, symmetry, k-points, plane-wave spheres, pseudopotential data |
| L3 | `src/operators` | Ewald, Hartree, slab dipole/2D Coulomb, pseudopotentials, XC kernels, density, `H psi`, Hubbard, GTO DF/grid/solvation/CPHF/RPA, periodic EXX |
| L4 | `src/solvers` | eigensolvers, occupations, mixing, the SCF loop |
| L5 | `src/derived`, `src/api` | forces, stress, crystal GIPAW NMR, periodic response/TenXC, and the four C ABI headers in `include/` (`loupdft.h`, `loupdft_gto.h`, `loupdft_solv.h`, `loupdft_molecular.h`) |

A file includes only its own layer and lower ones (`tools/check_layers.py`). The Python side is in
`loupdft/`; `loupdft/pyref` is the NumPy reference the operator tests compare with.

## What is not built

- **External-oracle verification for ultrasoft and PAW meta-GGAs (r²SCAN):** US and PAW r²SCAN paths are
  internally checked against finite differences and NC Si lattice constants, but lack an external oracle
  (and PAW one-center meta-GGA is host-only). LDA/PBE energies, forces and stress are gated against Quantum
  ESPRESSO on Au (ultrasoft), Si and ferromagnetic Fe2 (PAW, JTH 1.1), with DFT+U on Au 5d and Fe 3d.
  PAW-XML (GPAW format) is not read directly.
- **Hubbard projectors** other than `"atomic"` and `"ortho-atomic"` (Wannier functions, `"norm-atomic"`),
  DFT+U+V, and Hubbard background shells.
- **Blueprint items not built or opt-in only:** Householder tier 3 in the orthogonalisation ladder,
  default-on CUDA Graphs, a device Ewald sum (host OpenMP once per geometry), and pruned transforms for the
  meta-GGA stress (which uses library transforms).
- **Analytic forces/stress:** TenXC v10 does not provide nuclear gradients or periodic calculations.
  For molecular gradients, see the supported `TenXC.v6` and `TenXCV7.v8` routes. For periodic
  `System.tenxc_v7_forces_and_stress()`, use `SEX-1shot` without metallic smearing.
  Standalone conventional plane-wave hybrid SCF with forces/stress (e.g. HSE06/PBE0 relaxations) is not
  built. Analytic molecular nuclear gradients (`nuc_grad`) cover single-GPU dense DF HF/LDA/PBE/PBE0
  (closed- and open-shell, including solvation/embedding), not COSX/LDF or molecular meta-GGAs (`r2SCAN`).
- **Spin-orbit coupling (SOC), non-collinear magnetism, TDDFT, and 2-component pNMR:** Molecular pNMR uses
  the non-relativistic / scalar-ECP Curie approximation (free-electron $g_e$ or user-supplied 3×3 `g_tensor`,
  without internal 2-component $\Delta\mathbf{g}$ or ZFS). Crystal GIPAW NMR is closed-shell (`nspin=1`)
  only and not combined with slab electrostatics.
- **Standalone plane-wave MD driver:** Drive periodic MD through ASE (`loupdft.calculator.LoupDFT`) with
  `restart_xl` / `restart_xl_steps` for XL-BOMD. (Molecular QM/MACE MD is provided by
  `loupdft.qmml.CoupledQMMLMD`.)
- **Qualified core-$\tau$ NLCC convention for r²SCAN & vacuum r²SCAN below $10^{-8}$:** By default
  (`mgga_core_tau=1`), LoupDFT builds a smoothed model core $\tau_W[\rho_c]$ alongside $\rho_c$ and
  $\nabla\rho_c$ (Quantum ESPRESSO uses valence-only $\tau$; `mgga_core_tau=0` disables core $\tau$), with
  no all-electron r²SCAN reference yet to qualify either convention. In vacuum, r²SCAN can stall in a limit
  cycle around $\sim 3\times 10^{-9}$ density error (`PLAN.md`, section 8).
- **AMD ROCm / HIP hardware parity:** Compile-verified under ROCm 7.2+ with `loupdft_solv_nmr_rocm.zip`
  packaged for MI210, but end-to-end numerical parity on AMD GPUs remains pending.
- **MPI and multi-node execution:** Single-node multi-GPU only (`NativeUKS` and `nuc_grad` are single-GPU;
  dense molecular GIAO refuses `Ala8/pcSseg-3` on 4× 80 GB at 110.25 GiB/rank before allocation;
  [TenXC](plans/tenxc-v3.md#14-response-placement-and-cost) splits correlation nodes explicitly across
  `response_gpus`). See [Limitations & Roadmap](docs/limitations.md) for full details.

## Documentation

The documentation is at <https://fzwingel-ubt.github.io/LoupDFT/>: install and build guides, plane-wave DFT,
asymmetric slabs, molecular GTO (`NativeRKS`/`NativeUKS`), solvation, polarizable embedding & QM/MACE,
crystal GIPAW / molecular GIAO / correlated TenXC / Curie pNMR shielding, a dedicated
[TenXC v11 guide](https://fzwingel-ubt.github.io/LoupDFT/tenxc/), multi-GPU & ROCm/HIP,
verification, benchmarks, limitations, and Python/C API references. Its sources live in `docs/` and build
with `mkdocs build --strict` (`pip install -r tools/docs/requirements.txt`).

## Licence

LoupDFT is distributed under the MIT License (`LICENSE`, Copyright (c) 2026 Fabian Zwingel).
