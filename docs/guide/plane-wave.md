# Plane-Wave Periodic DFT

By default, LoupDFT's periodic engine runs the Kohn–Sham self-consistent field (SCF) cycle on a single GPU in C++20 and CUDA. Wavefunctions, densities, potentials, projectors, and mixing histories stay resident in a single pre-sized device arena, while the host reads eigenvalues, computes occupations and mixing weights, and checks convergence.

For multi-GPU k-point and band parallelism or the AMD ROCm/HIP build, see [Multi-GPU & ROCm/HIP](multi-gpu-and-rocm.md). For molecular all-electron Gaussian calculations, see [Molecular GTO & DF-RKS](molecular-gto.md).

## Core `System` workflow and atomic units

The primary Python interface is [`loupdft.system.System`](../reference/api.md), a context manager wrapping the C handle `ldft_system`. All inputs and outputs on `System` use **Hartree atomic units** (use [`loupdft.calculator.LoupDFT`](workflows-and-ase.md) when you want ASE's eV and Ångström conventions).

| Quantity | Unit on `System` | Convention |
| --- | --- | --- |
| Lattice vectors `cell` | Bohr | `(3, 3)` array; **rows** are lattice vectors $\mathbf{a}_1, \mathbf{a}_2, \mathbf{a}_3$ |
| Reciprocal vectors | $\text{Bohr}^{-1}$ | Rows of $B = 2\pi A^{-\mathsf{T}}$ |
| Atomic coordinates `frac` | Dimensionless | Fractional coordinates $\mathbf{x}$; Cartesian $\mathbf{r} = \mathbf{x} A$ |
| Energies, `ecut`, `ecut_rho`, `smearing_width` | Hartree (Ha) | Total reported `energy` is the free energy $F = E - TS$ |
| Forces | $\text{Ha}/\text{Bohr}$ | Raw analytic $-\partial F / \partial \mathbf{R}_a$ (no net-force subtraction on `System`) |
| Stress tensor | $\text{Ha}/\text{Bohr}^3$ | $\sigma_{\alpha\beta} = -\frac{1}{\Omega}\frac{\partial F}{\partial \varepsilon_{\alpha\beta}}$ (pressure-positive, matching Quantum ESPRESSO) |

Wavefunctions and densities follow the conventions

$$\psi_{n\mathbf{k}}(\mathbf{r}) = \frac{1}{\sqrt{\Omega}} \sum_{\mathbf{G}} c_{n\mathbf{k}}(\mathbf{G})\, e^{i(\mathbf{k}+\mathbf{G})\cdot\mathbf{r}}, \qquad \sum_{\mathbf{G}} |c_{n\mathbf{k}}(\mathbf{G})|^2 = 1,$$

$$\rho(\mathbf{r}) = \sum_{\mathbf{G}} \rho(\mathbf{G})\, e^{i\mathbf{G}\cdot\mathbf{r}}, \qquad \rho(\mathbf{G}) = \frac{1}{N_{\text{FFT}}} \sum_{\mathbf{r}} \rho(\mathbf{r})\, e^{-i\mathbf{G}\cdot\mathbf{r}}, \qquad \rho(\mathbf{0}) = \frac{N_e}{\Omega}.$$

### Minimal calculation

```python
import numpy as np
from loupdft.system import System

a = 10.2  # Bohr
cell = 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])

with System(
    cell=cell,
    species=["Si_ONCV_PBE-1.1.upf"],
    atom_species=[0, 0],
    frac=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
    ecut=15.0,
    kmesh=(4, 4, 4),
    symmetry=True,
    xc="pbe",
) as s:
    scf = s.scf()
    deriv = s.forces_and_stress()

print("Free energy (Ha):", scf["energy"])
print("Band gap (Ha):   ", scf["gap"])
print("Forces (Ha/Bohr):", deriv["forces"])
print("Stress (Ha/Bohr^3):\n", deriv["stress"])
```

Key lifecycle points:

- **Build-time vs. run-time parameters:** Parameters that shape the basis, GPU arena, or operators (`ecut`, `ecut_rho`, `fft1`/`fft2`/`fft3`, `nbands`, `nspin`, `xc`, `eigensolver`, `precision`, `real_gamma`, `dual_grid`, `fft_prune`, `fft_fused`, `fft_coop`, `paw_device`, `paw_device_share`, `hubbard_u:*`, `hubbard_shell:*`, `hubbard_projectors`, `dipole_correction`, `dipole_emaxpos`, `dipole_eopreg`, `dipole_eamp`, `coulomb_truncation`, `nmr`, `nmr_eig`, `gemm_emulation`, `k_window`, `band_tile`, `projector_tile`, `gpus`/`ngpu`, etc.) are fixed at `System(...)` construction and refused if passed later to `s.scf(...)`. Use `loupdft.system.split_params(params)` to separate a mixed dictionary cleanly.
- **Lazy, shared derivatives:** Calling `s.forces()` computes only forces; `s.stress()` computes only stress; `s.forces_and_stress()` computes both in one request, sharing the density-sphere fields and wavefunction adjoints (25–33% less work than calling them separately). Each returns the total tensor plus its individual energy-term breakdowns (`forces_ewald`, `forces_local`, `forces_core`, `forces_nonlocal`, `forces_hubbard`, `forces_augmentation`, `forces_dipole`; and `stress_kinetic`, `stress_hartree`, `stress_local`, `stress_xc`, `stress_core`, `stress_nonlocal`, `stress_hubbard`, `stress_augmentation`, `stress_ewald`, `stress_dipole`).
- **Default band count and top-band guard:** With `nbands=0` (default), the engine sets $n_{\text{bands}} = n_{\text{occ}} + \max(4, \lfloor n_{\text{occ}}/5 \rfloor)$ for fixed occupations, and $n_{\text{occ}} + \max(8, \lfloor (2 n_{\text{occ}} + 4)/5 \rfloor)$ when a smearing is given at construction. With smearing enabled, `scf()` fails if the highest band's filling exceeds `max_top_occupation` (default `1e-3`) at any k-point, catching under-provisioned empty bands before they corrupt the free energy.
- **Constant basis under strain:** Pass `basis_cell` (a `(3, 3)` lattice matrix in Bohr) at construction to keep the plane-wave index sets and FFT grid fixed to a reference cell while evaluating $\mathbf{k}+\mathbf{G}$ vectors on the strained `cell`—used by finite-difference stress checks and [`loupdft.elastic`](workflows-and-ase.md).
- **Dual grids (`ecut_rho > 4 * ecut`):** When `ecut_rho` exceeds $4\,\text{ecut}$ (typical for ultrasoft and PAW data sets at $8$–$12\times\text{ecut}$), `dual_grid=1` (default) builds a coarser $4\,\text{ecut}$ grid for wavefunction transforms and density accumulation, transferring fields to and from the fine density grid in reciprocal space (15–24% faster SCF at 8–12× cutoff). Set `dual_grid=0` to keep everything on the fine grid.
- **Profiling and introspection:** Pass `profile=1` (at construction or to `s.set(profile=1)` to reset counters) and call `s.profile()` for sorted per-phase wall times. Scalar and array state can be inspected with `s.get_i(key)`, `s.get_d(key)`, and `s.array(name, dtype, shape)`.

### Low-memory slab calculations with `eigensolver="streamed"`

Use this mode when even **one k-point with both spins** takes too much device memory, or when you need to stream a calculation with atomic DFT+U. It supports PBE with norm-conserving UPFs, collinear spin, smearing, fixed total moment, charged cells, the slab dipole correction and analytic forces. It does **not** lower the precision, discard empty states or change the k-mesh.

Each GPU owns a subset of k-points and keeps the full orbital block for **one (k-point, spin) channel** at a time. [Chebyshev-filtered subspace iteration](solvers-and-mixing.md#chebyshev-filtered-subspace-iteration-chefsi) works on band tiles, but orthogonalization and the projected eigenproblem still span all bands of that channel. The code gathers all eigenvalues **before** filling the bands, with one Fermi level across all ranks and both spins (one per spin at fixed moment). It then revisits the orbitals to accumulate the spin densities and Hubbard occupations. Analytic forces use the converged occupations and the same projectors. These extra transfers and repeated projector evaluations trade throughput for capacity; prefer resident SCF if it fits.

#### Plan before allocating

Use the actual cell, fractional positions, species order, UPFs and intended settings for both the host-only preflight and the run. Here `species[1]` is PseudoDojo Fe with a `3D` atomic wavefunction. The band count and $U$ illustrate a large spin-polarized slab, not converged choices for every system.

```python
from ase.units import Hartree
from loupdft.system import System

options = dict(
    cell=cell, species=species, atom_species=atom_species, frac=frac,  # cell in Bohr
    xc="pbe", ecut=1000.0 / Hartree, nbands=2000, nspin=2,
    kmesh=(2, 2, 1), kshift=(1, 1, 0), symmetry=False,
    smearing="marzari-vanderbilt", smearing_width=0.1 / Hartree,
    dipole_correction=True, hubbard_projectors="atomic",
    eigensolver="streamed", precision="double", gpus="0,1", gpu_split="k",
    band_tile=64, projector_tile=96, mix_history=8,
    **{"hubbard_u:1": 4.0 / Hartree, "hubbard_shell:1": "3D"},
)
plan = System.streamed_memory(**options)
print("Largest automatic GPU arena (GiB):", plan["arena_bytes"] / 2**30)
print("Total host orbitals (GiB):", plan["host_orbital_bytes"] / 2**30)
for rank in plan["ranks"]:
    print(rank["nk"], rank["npw_pad"], rank["arena_bytes"] / 2**30)
```

!!! warning "Check both host RAM and per-GPU headroom before running"
    The orbital backing (`host_wave_bytes` on a live rank, `host_orbital_bytes` summed across ranks in the plan) is **not the full host RAM requirement**. Both GPUs share the node's RAM. Budget additional space for CPU basis arrays, tables, libraries, the application and the OS.

    Each rank's `arena_bytes` is a planned reservation, **not measured peak VRAM**. The guard inside that reservation cannot pay for HIP/rocSOLVER, FFT plans, peer-to-peer staging or RCCL allocations outside it. The plan's `external_dense_allowance_bytes` and `peer_staging_bytes` are estimates, not bounds on all external allocations. As an initial planning margin, leave **about 8 GiB free per card** beyond its arena and other jobs' allocations. This is not a guarantee of fit. Measure peak usage through the SCF **and forces** on the target hardware before scaling up.

```python
with System(**options) as s:
    print(s.gpu_layout)  # actual k-point ownership
    r = s.scf(**{"start_mag:1": 0.25})
    if not r["converged"]:
        raise RuntimeError(f"Unconverged density: {r['rho_err']}")
    forces = s.forces()["forces"]
    print(r["energy"], r["magnetization"], r["top_occupation"])
```

- **Host RAM:** Each rank backs its orbitals in complex FP64: `16 * npw_pad * nbands * nspin * local_nk` bytes. Sum over ranks. For 610,000 padded plane waves and 2,000 bands, the active block alone is about **18.2 GiB** per GPU. With two spins and four unreduced k-points, the host orbitals alone require about **145.4 GiB** total (72.7 GiB per rank for equal shards). These are storage estimates, not measurements.
- **Symmetry:** Start with the full mesh (`symmetry=False`). Use `symmetry=True` (`--symmetry` in the electrode benchmark) only for supported configurations checked against the full mesh at the same energy and force tolerances. Even time reversal alone can reduce the shifted mesh. Re-plan after changing the mesh or geometry, check the retained `nk`, and use no more GPUs than retained k-points.
- **Device RAM:** In addition to that block, allow for the basis, FFT grids, density and potential, mixing history, projector tables, dense band matrices and scratch. At the example size a single 64-band complex tile takes about **0.58 GiB** and a 96-column complex projector tile about **0.87 GiB**; these two tiles are **not** the whole workspace. Lower `band_tile` (default `64`) and `projector_tile` (default `96`) to reduce scratch and re-plan. The projector tile must fit one complete atom of the largest species: count $2l+1$ columns for each `PP_BETA` radial projector. Neither width has to divide the total. Set the largest intended `mix_history` at construction. Adding GPUs does **not** split the active channel across devices.
- **Convergence:** The streamed default `chefsi_degree=0` adapts the filter degree; use an integer at least `2` for fixed degree. Keep sufficient empty bands above the smeared majority-spin states. Converge energy, forces and work functions against the margin; check `top_occupation` rather than weakening the guard. Use `s.set_positions()` for warm moves at fixed cell. For ASE, pass the solver, tiles and GPU selection in `LoupDFT(scf={...})`, set `charge` and `dipole_correction` on the calculator, and use `d3=True` for the separate host-side D3(BJ) correction. ASE takes eV for cutoff and smearing width; Hubbard strengths in `scf` are still in Ha.
- **Limits:** Use complex double precision, `ecut_rho=4*ecut`, reciprocal-space projectors and `hubbard_projectors="atomic"`. Use `s.forces()` only, not stress or combined derivatives. Do not combine with `k_window`, band splitting, real $\Gamma$, mixed precision, ultrasoft/PAW, meta-GGAs, orthogonalized Hubbard projectors, direct minimization, CUDA graphs, nondefault cold starts, wavefunction extrapolation, XL-BOMD or NMR.

### Streaming k-points with `k_window`

If the wavefunctions for all k-points do not fit on one GPU, pass `k_window=1` at construction to process one k-point at a time, **both spins together**. Use `s.scf()` followed by `s.forces()` for the free energy and analytic forces. Smearing, spin polarization and the slab dipole correction are supported. `s.get_i("k_windows")` reports the number of windows: a full `2×2×1` mesh with `symmetry=False` gives four for `k_window=1`, two for `k_window=2`. Zero (the default) or a window at least as large as the number of k-points after symmetry reduction keeps the resident path.

Choose the largest window that fits. The host must hold the full complex-double orbital array (16 bytes × spins × k-points × bands × padded plane waves). The GPU must still fit **at least one k-point**, including the eigensolver workspace, projectors, density grids and the basis arrays for all k-points. Each SCF iteration transfers orbitals for the eigensolve and density passes; forces require one additional upload pass. An overlapping final window counts each k-point only once.

`k_window` requires one GPU, norm-conserving pseudopotentials, double-precision LOBPCG and the standard density cutoff (`ecut_rho=4*ecut`). It cannot be combined with DFT+U, direct minimization or wavefunction restarts. Stress is unavailable: do not request `s.stress()` or `s.forces_and_stress()`.

!!! warning "One k-point can still be too large"
    In the slab example above, `k_window=1` needs about **36.4 GiB per device block** for both spins, and LOBPCG reserves ten full-size blocks. Use `eigensolver="streamed"` instead of `k_window` to process the two spins separately and avoid the full LOBPCG workspace.

## Pseudopotentials: NC, Ultrasoft, and PAW

LoupDFT reads Unified Pseudopotential Format (UPF v2) files added per species via `species=[...]`.

| Family | Supported features | Oracle verification | Notes |
| --- | --- | --- | --- |
| **Norm-conserving (NC)** | UPF v2, with or without non-linear core correction (NLCC), LDA / PBE / r2SCAN, DFT+U, GIPAW NMR | Quantum ESPRESSO 7.6 (LDA, PBE, DFT+U), QE 7.5 + Libxc (r2SCAN without NLCC), finite differences | Default path; supports all eigensolvers, `real_gamma`, `System.adopt`, `label_packed`, `rs_projectors` |
| **Ultrasoft (US)** | Augmentation charges $Q_{ij}(\mathbf{G})$, generalized overlap $S = I + B q B^\dagger$, screened $D_{ij}$, DFT+U ($S\phi$ and `ortho-atomic`), forces & stress, symmetry, `real_gamma`, GIPAW NMR | Quantum ESPRESSO 7.6 on fcc Au & Au pair (LDA/PBE, with/without U on 5d): $7.7\times 10^{-9}$–$4\times 10^{-8}\text{ Ha}$ | Requires `eigensolver="lobpcg"` or `"chefsi"`; set `ecut_rho` (typically $8$–$12\,\text{ecut}$) |
| **PAW** | Blöchl / Kresse–Joubert one-center Hartree + XC terms (matching QE 7.6 radial/angular discretization), DFT+U (`atomic` and `ortho-atomic`), spin polarization, forces & stress, symmetry, `real_gamma`, GIPAW NMR (`paw_as_gipaw`) | Quantum ESPRESSO 7.6 on JTH 1.1 Si2 and ferromagnetic Fe2 (PBE, with/without U on Fe 3d): $1.6\times 10^{-8}$–$1.9\times 10^{-8}\text{ Ha}$ | Requires `eigensolver="lobpcg"` or `"chefsi"` (see [CheFSI indefinite-$S$ caveat](solvers-and-mixing.md#chebyshev-filtered-subspace-iteration-chefsi)) |

### PAW one-center execution and `paw_single`

Inside each PAW augmentation sphere, the one-center energy difference is

$$E_{\text{PAW}} = \sum_a \left( E_{\text{H}}[n_1^a] + E_{\text{xc}}[n_1^a + n_c^a] - E_{\text{H}}[\tilde{n}_1^a] - E_{\text{xc}}[\tilde{n}_1^a + \tilde{n}_c^a] \right),$$

and its derivative $D^1_{ij} = \partial E_{\text{PAW}} / \partial B_{ij}$ joins the screened nonlocal matrix $D_{ij}$. Because the angular–radial XC quadrature involves $\sim 10^5$ points per atom and part, LoupDFT provides three controls:

| Parameter | Default | Role |
| --- | --- | --- |
| `paw_device` | `1` | Build-time. Evaluate PAW one-center XC on the GPU (`1`) or host (`0`). Radial densities, Numerov Hartree potentials, and $D^1$ Simpson integrals stay on the host. |
| `paw_device_share` | `-1.0` | Build-time. Fraction of atoms evaluated on the GPU while host OpenMP threads handle the rest simultaneously. `-1.0` uses all GPU on fast-FP64 cards (`fp64_ratio <= 4`) and a cost-model split on slow-FP64 cards. |
| `paw_single` | `1` | Run-time or build-time. Run one-center XC in FP32 on the GPU during single-precision SCF steps: `0` never, `1` on slow-FP64 devices (`fp64_ratio > 4`), `2` always. |
| `paw_step_energy` | `0` | Run-time. `0` approximates intermediate-step $E_{\text{PAW}}$ to first order from the input evaluation and evaluates the exact output $E_{\text{PAW}}$ at the final step only; `1` evaluates exact output $E_{\text{PAW}}$ every step. |

With `paw_single=1`, all atoms run on the GPU in FP32 during the early single-precision SCF steps (on an RTX 4000 Ada, a single-precision one-center call drops from 88 ms to 24 ms on Si64), while every double-precision step and the final energy stay in FP64 (whole calculations with `paw_single=0` and `2` agree to $10^{-9}\text{ Ha}$ and $10^{-7}\text{ Ha/Bohr}$). Even with these optimizations, on an RTX 4000 Ada the one-center terms take ~0.6 s out of a 3.2 s PAW SCF for 64-atom Si at $\Gamma$ (compared with 0.73 s norm-conserving).

!!! warning "Meta-GGAs with Ultrasoft and PAW data sets"
    Only **LDA and GGA** functionals are externally gated against Quantum ESPRESSO 7.6 for ultrasoft and PAW data sets. Quantum ESPRESSO rejects meta-GGAs with US/PAW outright, so there is no external oracle for r2SCAN + US/PAW. While LoupDFT includes an experimental host-only one-center meta-GGA path self-checked against finite differences (no GPU device path, no `paw_single` support, and grid $\tau$ carries no augmentation charge), treat US/PAW meta-GGA runs as unverified against an independent code. See [Limitations & Roadmap](../limitations.md).

## Exchange-correlation functionals

All exchange-correlation point kernels are generated symbolically with SymPy (`tools/xcgen/`) and compile directly into device and host code—no runtime Libxc dependency is needed. Every kernel is checked against Libxc 7 across 200,000 points per functional ($10^{-11}$ relative agreement for LDA and PBE, $10^{-10}$ for r2SCAN), and unpolarized calculations (`nspin=1`) dispatch to dedicated spin-unpolarized kernels that cut pointwise work roughly in half.

| `xc` string | Functional | Constants & notes |
| --- | --- | --- |
| `"lda_pz"`, `"pz"` | Slater exchange + Perdew–Zunger (1981) correlation | Discontinuous by $3.2\times 10^{-5}\text{ Ha}/e$ at $r_s = 1$; finite-difference energy tests should use PW92 or PBE when densities cross $\rho = 3/(4\pi)$ |
| `"lda_pw"`, `"pw"` | Slater exchange + Perdew–Wang (1992) correlation | Libxc `pw_mod` constants |
| `"pbe"` *(default)* | Perdew–Burke–Ernzerhof (1996) GGA | Libxc constants |
| `"lda_pw_qe"`, `"pbe_qe"` | PW92 / PBE with QE's rounded $f''(0)$ and $A$ constants | For exact oracle comparisons against Quantum ESPRESSO (differs from Libxc by $\sim 4\times 10^{-7}\text{ Ha/atom}$ in Si) |
| `"r2scan"` | Regularized–restored SCAN meta-GGA (Furness et al., 2020) | Libxc constants; SymPy generator (`tools/xcgen/gen_r2scan.py`) shares intermediate subexpressions between $e_{\text{xc}}$ and its derivatives $\partial e_{\text{xc}}/\partial(\rho, \sigma, \tau)$ |

### Two-pair meta-GGA Hamiltonian and kinetic energy density

In a meta-GGA, the Hamiltonian acquires the orbital-dependent kinetic potential term $-\frac{1}{2}\nabla\cdot\big(v_\tau(\mathbf{r})\nabla\psi\big)$ with $v_\tau = \partial e_{\text{xc}} / \partial \tau$. Evaluating the three Cartesian gradients explicitly requires four pairs of 3D FFTs per wavefunction. Using the identity $(\mathbf{k}+\mathbf{G})\cdot(\mathbf{k}+\mathbf{G}') = \frac{1}{2}(|\mathbf{k}+\mathbf{G}|^2 + |\mathbf{k}+\mathbf{G}'|^2 - |\mathbf{G}-\mathbf{G}'|^2)$ with $T = \frac{1}{2}|\mathbf{k}+\mathbf{G}|^2$, LoupDFT applies the exact same operator in a **two-pair form**:

$$-\frac{1}{2}\nabla\cdot\big(v_\tau \nabla\psi\big) = \frac{1}{2}\left[\, v_\tau (T\psi) + T(v_\tau\psi) \,\right] + \frac{1}{4}\left(\nabla^2 v_\tau\right)\psi,$$

folding $\frac{1}{4}\nabla^2 v_\tau$ into an effective local field $A(\mathbf{r}) = V_{\text{eff}}(\mathbf{r}) + \frac{1}{4}\nabla^2 v_\tau(\mathbf{r})$ once per potential update. Likewise, the kinetic energy density is accumulated via

$$\tau_s(\mathbf{r}) = \frac{1}{\Omega}\sum_{\mathbf{k}} w_{\mathbf{k}} \sum_n f_{n\mathbf{k}s}\, \operatorname{Re}\!\left[\psi_{n\mathbf{k}s}^* (T\psi_{n\mathbf{k}s})\right] + \frac{1}{4}\nabla^2 \rho_s(\mathbf{r}),$$

and the six $\tau$-stress components follow the analogous single-pair identity. This requires only **two FFT pairs per wavefunction** at general $\mathbf{k}$-points—and only **one complex FFT pair** at $\Gamma$ with real wavefunctions (packing $\psi + i\,T\psi$ into a single complex grid)—agreeing with the Cartesian gradient form to $10^{-11}$–$10^{-12}$. Pass `tau_gradient_form=1` at construction to force the four-pair Cartesian gradient form for debugging.

### Meta-GGA numerical guards and NLCC core-$\tau$ convention

- **Lower bound on $v_\tau$ (`mgga_vtau_floor`, default `-0.9`):** In low-density vacuum regions where $\nabla\rho \to 0$ and a single orbital dominates, r2SCAN's $v_\tau$ scales as $-0.2\,\rho^{-1/3}$ (reaching $-34$ for H$_2$ in a 16 Bohr box), making $-\frac{1}{2}\nabla\cdot((1+v_\tau)\nabla)$ unbounded below on fine grids. Clamping $v_\tau \ge -0.9$ keeps the kinetic operator positive definite while affecting only points with $\tau \sim 10^{-9}$. Values below `-1e10` disable the floor.
- **Smooth $\tau$ floor:** Inside the XC kernels, $\tau$ is smoothly floored at $t_0 = 10^{-4}\tau_{\text{unif}}(\rho)$ via $t_0 e^{\tau/t_0 - 1}$ for $\tau < t_0$ (with exact derivatives), eliminating force noise from Fourier ripples without hard clamping.
- **Core-$\tau$ NLCC convention (`mgga_core_tau`, default `1`):** Wherever a pseudopotential carries a non-linear core charge $\rho_c$ into $\rho$ and $\nabla\rho$, LoupDFT adds the core's kinetic energy density to $\tau$: for norm-conserving species, the von Weizsäcker form $\tau_W[\rho_c] = |\nabla\rho_c|^2 / (8\rho_c)$ convolved with a normalized 3D Gaussian of width $0.3\text{ Bohr}$ so ordinary plane-wave cutoffs resolve it cleanly (with exact force and stress terms). Because $\tau_v + \tau_W[\rho_c] \ge \tau_W[\rho_v + \rho_c]$, the iso-orbital indicator $\bar{\alpha}$ remains non-negative near cores. Setting `mgga_core_tau=0` puts $\rho_c$ into $\rho$ and $\nabla\rho$ only (entering the negative-$\bar{\alpha}$ branch). Note that Quantum ESPRESSO 7.5 follows a third convention (core charge in $\nabla\rho$ only, with a warning), causing a $0.48\text{ Ha/atom}$ offset on LiF with core-corrected F while agreeing to $7\times 10^{-9}\text{ Ha/atom}$ without NLCC. The engine prints a warning if `ecut_rho` does not resolve a species' core $\tau$.
- **Iso-orbital regularization (`mgga_alpha_reg`, default `-1`):** Smoothly regularizes $\alpha = (\tau - \tau_W)/\tau_{\text{unif}}$ below $0$ via $\tanh(\alpha)$ for ultrasoft/PAW data sets (`-1` enables it automatically for US/PAW and disables it for NC; `1` enables it for NC as well).
- **Vacuum r2SCAN caveat:** Molecules in large vacuum boxes with r2SCAN leave single precision after the first SCF step automatically, because large low-density $v_\tau$ stalls mixed precision; converging vacuum r2SCAN runs below `scf_rtol=1e-8` remains delicate (see [Limitations & Roadmap](../limitations.md)).

## Spin polarization, smearing, k-points, and symmetry

### Collinear spin polarization

Set `nspin=2` at construction for collinear spin-polarized calculations. Initial atomic spin polarization per species is set via `start_mag:<species>` in $[-1, 1]$ (run-time parameter).

- **With smearing:** Both spin channels share a single Fermi level $\mu$ unless `fixed_moment` is set.
- **With fixed occupations (`smearing="none"`):** `nspin=2` **requires** `fixed_moment` ($N_\uparrow - N_\downarrow$), which fills each spin channel separately to its own Fermi level (`fermi_up`, `fermi_down`). `fixed_moment` also works with smearing. Specify it at construction so the automatic band count accommodates the majority spin. It is a **whole-cell** constraint, not a local spin constraint on an Fe atom. For a chosen total $S_z=0,1,2$ use `fixed_moment=0,2,4`, respectively.
- Non-collinear magnetism and spin-orbit coupling are not implemented.

### Occupied and empty bands

`nbands` is the number of bands **per spin and k-point**. With automatic sizing (`nbands=0`), use `empty_bands=m` to replace the standard empty-state margin with a nonnegative integer $m$. The band count is then $\lceil (N+|M|)/2\rceil + m$, where $M$ is the fixed moment or zero. Do not combine this with an explicit positive `nbands`. For a free spin moment the margin must also cover the majority-spin excess. Check the returned `top_occupation` and converge the margin against energies, forces and work functions. Do not relax `max_top_occupation` to fit a memory budget.

After a converged calculation `s.hirshfeld()` returns a `[natoms, 2]` array of signed valence charges ($e$) and spin moments ($\mu_B$). These are **pseudo-valence**, not all-electron, Bader or Hubbard-projector populations. Following [Hirshfeld (1977)](https://doi.org/10.1007/BF00549096), both use the same normalized stockholder weight $w_a = n_a^0/\sum_b n_b^0$, with $n_a^0$ the sum of the UPF pseudo-atom (`PP_RHOATOM`) over its periodic images. The charge is $Z_a^\mathrm{val}-\int w_a n$ and the moment is $\int w_a(n_\uparrow-n_\downarrow)$. Negative proatom noise is clipped; in far vacuum outside every tabulated support the nearest periodic atom receives the weight (ties shared). The SCF density itself is never clipped. Core and compensating charges are excluded. Compare labels only with the same pseudopotentials and partition.

### Smearing schemes

Pass `smearing` (build-time or run-time, though passing it at construction ensures `nbands=0` reserves enough empty states) and `smearing_width` (in Ha, default `0.0`). With $x = (\mu - \varepsilon_{n\mathbf{k}s})/\sigma$ and spin degeneracy $g = 2/n_{\text{spin}}$, each state holds $g\,\theta(x)$ electrons and contributes $\sigma w_{\mathbf{k}} g\,s(x)$ to the entropy term $-TS$ of the free energy $F = E - TS$:

| `smearing` value | Accepted aliases | Occupation $\theta(x)$ | Entropy term $s(x)$ |
| --- | --- | --- | --- |
| `"none"` *(default)* | `"fixed"`, `""` | Step function (fixed integer filling) | $0$ |
| `"gaussian"` | `"gauss"` | $\frac{1}{2}\operatorname{erfc}(-x)$ | $-\frac{1}{2\sqrt{\pi}}e^{-x^2}$ |
| `"fermi-dirac"` | `"fd"`, `"f-d"` | $\frac{1}{1 + e^{-x}}$ | $f\ln f + (1-f)\ln(1-f)$ |
| `"methfessel-paxton"` | `"mp"`, `"m-p"` | $\frac{1}{2}\operatorname{erfc}(-x) + \frac{x}{2\sqrt{\pi}}e^{-x^2}$ (1st order) | $\frac{x^2 - 1/2}{2\sqrt{\pi}}e^{-x^2}$ |
| `"marzari-vanderbilt"` | `"mv"`, `"m-v"`, `"cold"` | $\frac{1}{2}\operatorname{erf}(x_p) + \frac{1}{\sqrt{2\pi}}e^{-x_p^2} + \frac{1}{2}$, $x_p = x - \frac{1}{\sqrt{2}}$ | $\frac{x_p}{\sqrt{2\pi}}e^{-x_p^2}$ |

For the non-monotone schemes (`"methfessel-paxton"` and `"marzari-vanderbilt"`), $N(\mu)$ can have multiple roots; LoupDFT brackets and selects the root closest to the Gaussian Fermi level of the same width (dos Santos & Marzari, 2023) so the solution never jumps onto a spurious empty-band root.

### k-point meshes and space-group symmetry

Provide either an explicit list `kpts` (fractional `(nk, 3)`) with `weights` (summing to 1), or a Monkhorst–Pack mesh:

$$\mathbf{k}_{i_1 i_2 i_3} = \left(\frac{i_1 + s_1/2}{n_1},\; \frac{i_2 + s_2/2}{n_2},\; \frac{i_3 + s_3/2}{n_3}\right), \qquad \texttt{kmesh}=(n_1,n_2,n_3),\; \texttt{kshift}=(s_1,s_2,s_3).$$

When `symmetry=True` (default `False` on `System`, `True` on ASE [`LoupDFT`](workflows-and-ase.md)):

- LoupDFT's built-in space-group finder (`src/crystal/symmetry.cpp`, verified against `spglib`) finds the crystal's symmetry operations and combines them with time-reversal symmetry ($\mathbf{k} \leftrightarrow -\mathbf{k}$) to reduce the Monkhorst–Pack mesh to its irreducible wedge.
- By default, only operations compatible with both the FFT grid and the k-point mesh are retained, matching Quantum ESPRESSO and preserving exact equivalence between symmetric and unsymmetric runs ($10^{-8}\text{ Ha/atom}$, $10^{-7}\text{ Ha/Bohr}$). Set `symmetry_all_translations=1` to keep fractional translations that do not fall on the FFT grid.
- Density, forces, stress, PAW one-center arrays, and DFT+U occupation matrices are symmetrized automatically. Density symmetrization runs by precomputed reciprocal-sphere orbits (`sym_orbits=1`, cutting 1536-operation Si64 symmetrization from 0.69 s to 0.6 ms), and XC can be evaluated once per grid orbit (`xc_orbits=1`).
- Atoms that are chemically identical but meant to break symmetry (such as opposite-spin antiferromagnetic sublattices) must be entered as distinct species entries.
- If a mesh is not reduced by the symmetry operations (for instance $\Gamma$ alone), the symmetry group is dropped automatically to avoid unnecessary overhead.

## Asymmetric slabs, dipole correction, and 2D Coulomb truncation

Under 3D periodic boundary conditions, an asymmetric slab (such as an adsorbate on one side of a metal surface like $\mathrm{Au}(111)+\mathrm{CO}$) creates a net surface dipole $\mu_z$ that induces a spurious electric field $E_{\mathrm{spurious}} = -4\pi \mu_z / \Omega$ across the vacuum and onto the adsorbate, preventing flat vacuum levels and slowing adsorption-energy convergence as $O(1/L_z)$. LoupDFT provides two complementary slab-electrostatics methods matching Quantum ESPRESSO 7.6, both requiring $\mathbf{a}_1, \mathbf{a}_2$ in the $xy$-plane and $\mathbf{a}_3 = (0, 0, L_z)$ with $L_z > 0$:

### Self-consistent $z$-dipole correction (`dipole_correction`, `dipole_eamp`)

Implements the Neugebauer–Scheffler (1992) / Bengtsson (1999) dipole layer and optional external sawtooth electric field along $z$ (Quantum ESPRESSO `tefield + dipfield`, `edir=3`):

- **Build-time parameters:**
  - `dipole_correction=True` (default `False`): enables the self-consistent compensating dipole field $E_{\mathrm{dip}} = 4\pi \mu_z / \Omega$.
  - `dipole_emaxpos="auto"` (default; or a float in $[0, 1)$): fractional $z$ start of the sawtooth turnaround ramp. For ordinary neutral slabs `"auto"` centers the ramp in the largest periodic vacuum gap and freezes it across `System.set_positions()`. With a counterelectrode or dielectric the default instead centers the ramp on the cell boundary, independent of geometry.
  - `dipole_eopreg=0.1` (default, strictly in $(0, 1)$): fractional width of the turnaround ramp. The engine refuses atoms (and ultrasoft/PAW augmentation spheres) that enter the jump region $[\text{emaxpos}, \text{emaxpos} + \text{eopreg}]\bmod 1$.
  - `dipole_eamp=0.0` (default, Ha/Bohr): optional external electric field along $+z$ (active with `dipole_correction=True` or `False`).
- **Variational energy, forces, and stress:** With $E_{\mathrm{eff}} = E_{\mathrm{amp}} - E_{\mathrm{dip}}$ and sawtooth profile $u(z) = \mathrm{saw}(s_z)\,L_z$, the potential $V_{\mathrm{saw}}(z) = E_{\mathrm{eff}}\,u(z)$ is the exact functional derivative of $E_{\mathrm{dip}} = -E_{\mathrm{amp}}\mu_z + \frac{2\pi}{\Omega}\mu_z^2$ (when `dipole_correction=True`), giving analytic ionic forces $\mathbf{F}_I^{\mathrm{dip}} = Z_I E_{\mathrm{eff}}\,\hat{\mathbf{z}}$ (`forces_dipole`) and exact analytic stress (`stress_dipole`).
- **Symmetry filtering:** When `dipole_correction=True` or `dipole_eamp != 0`, LoupDFT automatically filters both `symmetry_ops` and `invariant_operations` to the closed subgroup that fixes $z$ ($W_{22} = +1$, $W_{20}=W_{21}=W_{02}=W_{12}=0$) with zero fractional $z$-translation ($t_z \equiv 0 \pmod 1$). In-plane slab symmetries such as $C_{3v}$ on $\mathrm{Au}(111)+\mathrm{CO}$ (6 operations) are preserved automatically.
- **Vacuum levels, work functions, and planar potential:** Every converged SCF returns `e_dipole`, `dipole`, `dipole_el`, `dipole_ion`, `dipole_field`, `dipole_emaxpos`, `dipole_jump_charge`, `vacuum_slope`, `v_vac_low`, `v_vac_high`, `work_function_low`, and `work_function_high` (all in Ha / atomic units). Vacuum plateaus are extracted from the planar-averaged **electrostatic** potential $\bar{V}_{\mathrm{es}}(z) = \langle V_{\mathrm{H}} + V_{\mathrm{loc}} + V_{\mathrm{saw}}\rangle_{xy}$ (excluding $V_{\mathrm{xc}}$, matching QE `pp.x` / `.ef1`), satisfying the Helmholtz relation $V_{\mathrm{vac,high}} - V_{\mathrm{vac,low}} = -4\pi \mu_z / A$. When `dipole_eamp != 0`, vacuum levels and work functions return `NaN`. Call `s.planar_potential()` for the full 1D arrays `z` (fractional coordinates in $[0, 1)$), `v_elstat` (Ha), and `rho` ($e/\text{Bohr}^3$).

```python
with System(
    cell=cell, species=species, atom_species=atom_species, frac=frac,
    ecut=16.0, kmesh=(4, 4, 1), symmetry=True, xc="pbe",
    smearing="marzari-vanderbilt",
    dipole_correction=True, dipole_emaxpos="auto", dipole_eopreg=0.1,
) as s:
    r = s.scf(smearing_width=0.015)
    deriv = s.forces_and_stress()
    pp = s.planar_potential()
print("Work functions (Ha):", r["work_function_low"], r["work_function_high"])
print("Dipole (e*Bohr):    ", r["dipole"], "  slope (Ha/Bohr):", r["vacuum_slope"])
```

### 2D Coulomb truncation (`coulomb_truncation="2d"`)

Implements the Sohier–Calandra–Mauri (2017) 2D Coulomb cutoff (Quantum ESPRESSO `assume_isolated="2D"`), removing periodic electrostatic image interactions along $z$ completely by replacing $4\pi/G^2$ with $(4\pi/G^2)\,f_{2\mathrm{D}}(\mathbf{G})$, where $f_{2\mathrm{D}}(\mathbf{G}) = 1 - (-1)^{m_3} e^{-G_\parallel L_z / 2}$:

- Applied consistently across the Hartree potential and energy, the local pseudopotential (including the short-range $\mathbf{G}=\mathbf{0}$ limit $v_{\mathrm{loc}}^{\mathrm{sr}}(0)$), an overflow-safe Parry (1975/1976) 2D Ewald sum with the exact QE $\mathbf{G}=\mathbf{0}$ energy and stress shift, the LDOS/dielectric screening mixer, analytic forces, and analytic 2D stress (both in-plane $\sigma_{xx}, \sigma_{yy}, \sigma_{xy}$ and out-of-plane $\sigma_{zz}$).
- **Thickness requirement:** The minimum periodic atomic $z$-span must satisfy $d_{\mathrm{ion}} < L_z / 2$ (checked at build time and on `set_positions()`). Because the flat 2D vacuum plateau around $z_c \pm L_z/4$ has width $L_z/2 - W_e$ (where $W_e \approx d_{\mathrm{ion}} + 2 d_{\mathrm{tail}}$ is the full electronic thickness including vacuum tails), obtaining flat plateaus for work functions requires $L_z \gtrsim 2(d_{\mathrm{ion}} + 10\text{–}14\text{ Bohr})$ — whereas the dipole correction only needs enough vacuum to separate the slab from the jump region, so dipole correction is usually more compact for thick metal slabs.
- **Symmetry filtering:** Filters to the closed subgroup that does not mix $z$ with $x, y$ ($W_{20}=W_{21}=W_{02}=W_{12}=0$, keeping horizontal mirrors and inversions such as $D_{6h}$ for graphene and $D_{3d}$ for silicene).
- **2D vacuum plateaus:** When `coulomb_truncation="2d"` and `dipole_eamp == 0`, `v_vac_low`, `v_vac_high`, `work_function_low`, and `work_function_high` are extracted from the flat vacuum plateaus around $z_c \pm L_z/4$ (strictly inside the $|z - z_c| < L_z/2$ cutoff window).
- **Combining with external fields:** `coulomb_truncation="2d"` **cannot** be combined with `dipole_correction=True` (refused at build time — 2D truncation already decouples periodic images), but **can** be combined with a bare external sawtooth electric field (`coulomb_truncation="2d", dipole_correction=False, dipole_eamp != 0`).

### Charge and counterelectrodes

Set `System(..., tot_charge=q)` at construction. Positive $q$ **removes** electrons: `nelec` is $N=\sum_a Z_a^\mathrm{val}-q$. The SCF returns both `tot_charge` and `nelec`. Use a finite-width smearing for fractional filling. Integer closed shells can use fixed occupations; never round the charge to fill a band.

- **3D periodic:** the omitted Coulomb zero mode corresponds to a uniform compensating background. This is a periodic charged-cell energy, **not** an isolated-ion limit. Converge cell size and use a consistent finite-size convention before comparing ions.
- **Slab:** use `dipole_correction=True` or `coulomb_truncation="2d"`. A charged slab has an oppositely charged uniform sheet at fractional `countercharge_z` (default `0.8`). Set it explicitly for a reproducible capacitor geometry, including for the neutral reference. A value below the slab on the open branch selects the low side; above selects the high side. Choose a charge-free region well away from every ion and electron tail (at least 2 Bohr from ions), outside the jump and solvent. With `"2d"` the ions **and sheet** must span less than half the cell height; allow additional room for the electronic tails and flat vacuum. A sheet changes the physical capacitance: its location is not an arbitrary gauge.
- **Derivatives:** request `s.forces()`; stress is unavailable for charged cells, fixed gates and dielectrics. The counterelectrode is anchored outside the atoms: the sum of forces on the atoms need not be zero.

For a fixed sheet, `e_countercharge` includes coupling and sheet self-energy. The charge derivative includes the explicit change of compensating charge as $N$ changes. The potential conjugate to electron number is `electron_mu` $=dF/dN=E_F-$ `v_reference` in Ha, with $E_F=(E_{F,\uparrow}+E_{F,\downarrow})/2$ at fixed moment. `countercharge_side` is $-1$ (low), $+1$ (high), or $0$ (inactive). `work_function_low` and `work_function_high` are **independent samples**, not terms to substitute in this derivative. With a gate or dielectric they require a flat, low-density region outside the sources and return `NaN` if unavailable. Inspect `s.planar_potential()` and converge the vacuum and sampling grid. See [constant potential with ASE](workflows-and-ase.md#fixed-charge-and-constant-potential).

### Fixed planar dielectric

With the dipole correction, set `solvent_epsilon` (relative permittivity) and `solvent_zmin`, `solvent_zmax` (fractional endpoints, $0\le z_\min<z_\max\le1$). The interval must be ion-free and exclude both the sheet and the sawtooth jump. Do not combine with an external field or the 2D cutoff. Put it between the slab and the sheet, leaving room for the actual surface and explicit solvent. Keep both boundaries fixed across the dataset.

The continuum screens only the longitudinal, plane-averaged field ($G_\parallel=0$). In Gaussian atomic units the energy change is $A\int(\epsilon^{-1}-1)D_z^2\,dz/(8\pi)$ from the planar Gauss law. It enters the SCF potential, energy (`e_solvation`), forces and charge derivative. This is a planar capacitor model, not an atom-shaped cavity, electrolyte double layer, general three-dimensional implicit solvent or replacement for local water chemistry.

## GPU acceleration: real $\Gamma$, pruned/fused FFTs, precision schedule, and Ozaki emulation

### Real $\Gamma$-point wavefunctions (`real_gamma`)

When the only k-point is $\Gamma$, wavefunctions are real in direct space so $c(-\mathbf{G}) = c^*(\mathbf{G})$. LoupDFT stores only the half-sphere ($\mathbf{G} = \mathbf{0}$ real, $\mathbf{G} \neq \mathbf{0}$ scaled by $\sqrt{2}$), packs **two real wavefunctions into one complex 3D FFT** ($\psi_a + i\psi_b$, or $\psi + i\,T\psi$ for meta-GGAs), and replaces complex BLAS calls with real GEMMs and real symmetric eigensolvers.

- `real_gamma=-1` *(default)*: enabled automatically when `kpts` is $\Gamma$ alone, `eigensolver` is `"lobpcg"` or `"chefsi"`, and `tau_gradient_form=0`. Works with DFT+U (`atomic` and `ortho-atomic`), ultrasoft, PAW, and meta-GGAs.
- `real_gamma=0`: forces complex full-sphere wavefunctions (required for `s.array("psi", ...)`, `label_packed`, and GIPAW `nmr()`).
- `real_gamma=1`: requires real $\Gamma$-point mode and raises an error if preconditions are not met.

### Pruned and fused register FFTs (`fft_prune`, `fft_fused`, `fft_coop`, `LDFT_FFT108_COOP`)

Because the plane-wave wavefunction sphere occupies only half the reciprocal box along each axis, LoupDFT prunes empty $x$-slabs and fuses the 1D $x$-transforms directly with the real-space potential product or density accumulation in generated register kernels (`tools/fftgen/gen_fused_x.py`):

- **Slab pruning (`fft_prune=1`, default):** skips empty $x$-slabs outside the wavefunction sphere whenever at least a quarter of the slabs are empty ($4(2 m_x + 1) \le 3 N_1$). The $y$–$z$ planes run through batched cuFFT/rocFFT; only occupied slabs are transformed.
- **Fused register $x$-kernels (`fft_fused=2`, default):** performs inverse $x$-FFT, multiplication by $V_{\text{eff}}$ (and $v_\tau$ for meta-GGAs), and forward $x$-FFT in one register-resident pass for 24 generated line lengths:

  `16, 18, 20, 24, 25, 27, 30, 32, 36, 40, 45, 48, 50, 54, 60, 64, 72, 75, 80, 81, 90, 96, 100, 108`

  Modes: `0` off (library FFTs), `1` FP32 only, `2` both FP32 and FP64. Any other $N_1$ length falls back automatically to library transforms. Density and $\tau$ accumulation use matching fused $x$-kernels without floating-point atomics, summing in a fixed deterministic order so repeated runs are bitwise identical.
- **Warp-cooperative $x$-transforms (`fft_coop=1`, default):** splits long lines across 2 or 4 warp lanes via warp shuffles to avoid register spilling (supported for the 12 even lengths `40` through `108`). Mode `0` off, `1` automatic above spill thresholds ($N_1 \ge 80$ in FP32, $N_1 \ge 48$ in FP64), `2` all supported even lengths $\ge 40$.
- **Cooperative $108^3$ FFT kernels (`LDFT_FFT108_COOP` environment variable):** for $N_1 = 108$ grids (e.g., Si216 at 15 Ha), `LDFT_FFT108_COOP=2` enables cooperative local 108-point $x$-transforms (using the `block108` kernel in FP64), and `LDFT_FFT108_COOP=3` additionally enables a shared-memory FP32 $y$–$z$ plane transform (`plane108`) on cubic $108^3$ grids when the device provides at least $108 \times 109 \times 8 \approx 93\text{ KiB}$ of opt-in shared memory per block (falling back to the library on GPUs with 64 KiB LDS such as AMD MI200/MI300). See [Environment Variables](../reference/environment.md).

### Precision schedule and cuBLAS Ozaki fixed-point emulation

Consumer and workstation GPUs such as the RTX 4000 Ada execute FP64 matrix products roughly 35–64× slower than FP32. LoupDFT addresses this with a two-stage precision schedule (`precision="mixed"`, default; `"double"` disables it):

1. **Early SCF iterations (FP32):** Wavefunctions and `Lobpcg<float>` run in single precision (with single-precision Rayleigh–Ritz for real $\Gamma$ wavefunctions, `fp32_ritz=1`) until the density error drops below `fp32_until` (default `1e-4`) or stalls. Large cold starts on NVIDIA Ampere or newer may use the [TF32 predictor](solvers-and-mixing.md) for early orbital products.
2. **Convergence tail (FP64 Ritz + FP32 search):** Wavefunctions are promoted to FP64 in `LobpcgMixed`. Ritz vectors $X$ and $HX$ are maintained in FP64 while search blocks $W, P$ and small updates run in FP32, with periodic FP64 refreshes of $HX$. **Convergence is declared in double precision only**, matching pure FP64 runs to $10^{-8}\text{ eV/atom}$ and $10^{-6}\text{ eV/Å}$.

On an RTX 4000 Ada for 64-atom Si ($\Gamma$, PBE), this progression cut SCF wall time from **34 s** (pure FP64) to **6.2 s** (mixed complex), **3.3 s** (real $\Gamma$), **2.2 s** (pruned/fused FFTs + FP32 Ritz), and **0.78 s** with subsequent tail-solver and automatic-Kerker optimizations. See [Eigensolvers & SCF Mixing](solvers-and-mixing.md) for tuning parameters and [Performance Benchmarks](../benchmarks.md) for full tables.

For the remaining large FP64 matrix multiplications (such as $n_{\text{band}} \times n_{\text{band}}$ Gram matrices and rotations on large supercells), LoupDFT enables **cuBLAS FP64 fixed-point emulation** (Ozaki-style INT8 tensor-core emulation in CUDA 12.9+/13):

| Parameter | Default | Meaning |
| --- | --- | --- |
| `gemm_emulation` | `3` | `0` off (native FP64), `1` performant strategy globally, `2` eager strategy globally, `3` per-product dispatch above a measured flop crossover |
| `gemm_mantissa_bits` | `0` | Fixed mantissa bit count (`0` selects dynamic in modes 1–2 and `46` bits in mode 3) |
| `gemm_emulation_work` | `0.0` | Explicit minimum flop threshold (real multiplications) for mode 3; `0.0` calibrates once per device |

In mode `3`, `Device::calibrate_gemm_emulation()` benchmarks native vs. emulated `DGEMM` once per GPU and caches the crossover (only triggered when a system's largest product exceeds $2\times 10^8$ real multiplications). On an RTX 4000 Ada, the measured crossover is $3.2\times 10^9$ multiplications—leaving 64-atom cells on native FP64 while accelerating Si216 SCF from **59 s to 36.5 s** and its forces/stress from **1.02 s to 0.36 s** at identical energy. (On datacenter GPUs with fast native FP64 such as A100/H100, the calibration automatically keeps products on native FP64.)

!!! note "Optional real-space projectors at $\Gamma$"
    For norm-conserving real $\Gamma$-point systems, `rs_projectors` (default `0.0`, reciprocal space) enables King–Smith Gaussian-masked real-space non-local projectors with sphere radius factor `rs_projectors` (e.g., `2.5`) and mask exponent `rs_mask` (default `2.0`). Forces, stress, and Hubbard projectors always remain in reciprocal space.

## Periodic exact exchange, GKS, and TenXC through v8 { #periodic-exact-exchange-gks-and-tenxc-v5v71 }

Starting from a converged single-GPU norm-conserving `System` on a full uniform k-mesh (`symmetry=False`), LoupDFT provides post-SCF exact-exchange, nonlocal van der Waals, and fifth-rung correlation methods that never alter the parent SCF state or its forces:

- **`s.exx(omega=0.42)`:** Frozen valence exact exchange (`e_x`, `e_x_lr`, `e_x_sr`) and Born–von Karman zero-mode corrections (`chi`, `chi_lr`, `chi_sr`) in Ha/cell for spin-paired insulators.
- **`s.rvv10(b=10.0, c=0.0093)`:** $O(N \log N)$ periodic rVV10 nonlocal van der Waals correlation energy on the density FFT grid (`src/operators/periodic_rvv10.cu`).
- **`s.tenxc_v7(...)` & `s.tenxc_v7_tm(...)` (v7.1 benchmark settings):** Zero-outer-loop `SEX-1shot` ($W_0 = W[\mathrm{r}^2\mathrm{SCAN}]$, `0.35 eV` 8-insulator gap MAE and `0.00 eV` metallic safeguards on `ReO3`/`Li`) + pure LR-only Bloch-ISDF `Full-PGG` / exact-FFT `PGG+UEG(c_s=1.0)` + resummed metallic `rSE(∞)` + SR-r²SCAN (`tenxc_v7_tm()` enables the optional zero-$\sigma^2$ `MR-OS-Ring` channel for correlated 3d oxides/metals; unresummed $\sigma^2=4$ MP2 is intentionally excluded in periodic solids). `3.1–7.1×` faster than `tenxc_v6()` on Si supercells and `4.8×` faster on Ice VIII.
- **`s.tenxc_v6(...)` & `s.tenxc_v5(...)` (also `s.tenxc()` and `s.tenxc_v4()`):** Dielectric-dependent hybrid GKS (`a_lr_scf="ddh"` $\to 1/\varepsilon_\infty$ for insulators, `0` for metals) + G-space LR-dRPA (`v5`) and Bloch-ISDF + 3D $k$-FFT SOSEX/AXK (`v6`, `21–81×` faster than legacy dense G-space SOSEX), with $q \to 0$ optical head/wings, Drude response, collinear spin (`nspin=1,2`), smearing, NLCC, rank-revealing ACE, and anisotropic $O(1/V_{\text{super}})$ LR-EXX quadrupole finite-size correction.

```python
with System(
    cell=cell, species=["Si_ONCV_PBE-1.1.upf"], atom_species=[0, 0],
    frac=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
    ecut=18.0, kmesh=(2, 2, 2), symmetry=False, nbands=16, xc="r2scan",
) as s:
    s.scf()
    v7 = s.tenxc_v7()
print("Periodic TenXC total (Ha):", v7["e_tot"], "gap (eV):", v7["gap"] * 27.211386)
```

### Periodic TenXC forces and stress { #periodic-tenxc-derivatives }

The v8 presets retain the `System.tenxc_v7()` and `System.tenxc_v7_tm()` names. The former uses `a_sr=0.0` and one-shot screened exchange by default; the latter includes the opposite-spin ring for transition metals. Both support `symmetry=True` with Bloch unfolding. See the [silicon example](../quickstart.md) and [solid-state timings](../benchmarks.md).

Use `s.tenxc_v7_forces_and_stress()` for the supported one-shot calculation, **not** the parent `s.forces_and_stress()`. The returned `forces` and `stress` are in Ha/bohr and Ha/bohr³. Iterated screened exchange (`sex_mode="scf"`) and metallic smearing are outside the derivative scope. See [limitations](../limitations.md) for the supported spin and projector combinations. TenXC v10 is molecular only.

## Where to go next

- Run periodic fifth-rung `System.tenxc_v7()` / `tenxc_v7_tm()` / `tenxc_v6()` / `tenxc_v5()`: [TenXC API](../reference/api.md#tenxc-functional)
- Add Hubbard corrections on localized shells: [DFT+U](dft-plus-u.md)
- Compute crystal GIPAW NMR shieldings: [NMR Shielding (GIPAW & GIAO)](nmr.md)
- Tune eigensolvers, Kerker/dielectric/LDOS mixing, and precision schedules: [Eigensolvers & SCF Mixing](solvers-and-mixing.md)
- Accelerate relaxations and ab initio MD: [Warm Restarts & XL-BOMD](restarts-and-xlbomd.md)
- Drive calculations from ASE, phonons, elasticity, folding, or concurrent labeling: [Workflows & ASE](workflows-and-ase.md)
- Review oracle checks and references: [Oracle Verification](../verification.md), [Literature & Citations](../reference/papers.md)
