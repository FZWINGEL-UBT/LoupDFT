# Limitations & Roadmap

LoupDFT is research software under active development. Every feature that *is* claimed has an explicit oracle gate ([Oracle Verification](verification.md)); this page documents what is **not** built, what lacks an external oracle, and the known numerical, scaling, and hardware boundaries compiled from `README.md`, `PLAN.md`, and `plans/tenxc-v3.md`.

## Plane-wave pseudopotentials and meta-GGAs

### PAW and ultrasoft meta-GGAs (r²SCAN)

- **No external oracle yet:** Norm-conserving, ultrasoft, and PAW datasets are gated against Quantum ESPRESSO 7.6 for LDA and PBE (including DFT+U). Ultrasoft and PAW r²SCAN paths have been implemented and checked internally against central finite differences of forces/stress and against norm-conserving Si lattice constants (`PLAN.md` §10), **but no external reference code was available to oracle-verify PAW/ultrasoft r²SCAN directly**.
- **PAW one-center meta-GGA is host-only:** While LDA/PBE PAW one-center exchange-correlation runs on the GPU (shared with host threads on slow-FP64 cards, with `paw_single` during FP32 early steps), PAW one-center meta-GGA evaluation runs on the host only. Even for PBE PAW, one-center terms take ~0.6 s of a 3.2 s Si64 SCF on an RTX 4000 Ada (compared with 0.73–0.78 s norm-conserving).
- **PAW-XML (GPAW format) is not read:** PAW datasets must be supplied in UPF v2 format (for example, JTH 1.1 UPF).

### Core-$\tau$ NLCC convention for r²SCAN vs. Quantum ESPRESSO

Standard PBE/LDA norm-conserving pseudopotentials with non-linear core corrections (NLCC) supply a model core charge density $\rho_c(r)$ without a core kinetic energy density $\tau_c(r)$:

- By default (`mgga_core_tau=1`), LoupDFT constructs a model core kinetic energy density alongside $\rho_c$ and $\nabla\rho_c$ — smoothed von Weizsäcker $\tau_W[\rho_c] = |\nabla\rho_c|^2 / (8\rho_c)$ convolved with a 0.3 Bohr 3D Gaussian for norm-conserving species (bare form for US/PAW, all-electron core orbitals from `PP_GIPAW_CORE_ORBITALS` in PAW one-center spheres) — keeping $\bar{\alpha} \ge 0$ near atomic cores and ensuring smooth forces and stress.
- Quantum ESPRESSO 7.5 uses a different convention (core charge in $\rho$ and $\nabla\rho$ without core $\tau$, differing by ~0.48 Ha/atom on LiF with F NLCC; setting `mgga_core_tau=0` disables core $\tau$ in LoupDFT). Without NLCC, the two codes agree to $7 \times 10^{-9}\ \mathrm{Ha/atom}$ across seven stored Libxc-QE 7.5 references.
- **No all-electron r²SCAN reference** is currently at hand to qualify either core-$\tau$ convention (the ACWF reference set is PBE).

### r²SCAN in vacuum below $10^{-8}$ density error

Midway between periodic images of an isolated molecule in vacuum, $\nabla\rho \to 0$ and one orbital dominates ($\bar{\alpha} \to 0$), causing bare r²SCAN $v_\tau = \partial e_{\mathrm{xc}}/\partial\tau \sim -0.2\rho^{-1/3}$ to fall below $-1$ (measured down to $-34$ in $\mathrm{H}_2$ in a 16 Bohr box), which makes the kinetic operator $-\tfrac{1}{2}\nabla \cdot ((1 + v_\tau)\nabla)$ unbounded below on fine grids. LoupDFT applies a floor `mgga_vtau_floor = -0.9` (affecting only regions with $\tau \sim 10^{-9}$). At standard tolerances vacuum r²SCAN converges cleanly, but tightening `scf_rtol` below $10^{-8}$ (for example, `1e-9`) can stall in a limit cycle around $\sim 3 \times 10^{-9}$ due to the steep potential response at ultra-low density (`PLAN.md` §8).

### Other plane-wave basis and solver constraints

- **CheFSI with indefinite PAW overlap $S$:** PAW datasets whose overlap matrix $S$ is indefinite on the plane-wave basis (such as JTH 1.1 Si) are refused by CheFSI (no deflation is built; `PLAN.md` §6). Use LOBPCG (default) or Davidson instead.
- **`System.adopt` and ultrasoft sets:** Cell-change wavefunction adoption (`System.adopt`) is not built for ultrasoft pseudopotentials (`loupdft/system.py`).
- **Slab electrostatics constraints (`dipole_correction`, `coulomb_truncation="2d"`):** Both modes require $\mathbf{a}_1, \mathbf{a}_2$ in the $xy$-plane and $\mathbf{a}_3 = (0, 0, L_z)$ with $L_z > 0$ (`edir=3` only). Combining `coulomb_truncation="2d"` with `dipole_correction=True` is refused (combining `2d` with a bare external field `dipole_eamp != 0` is supported). Neither slab mode is supported inside `label_packed` or crystal GIPAW `nmr()`, and `elastic.stiffness()`/`elastic.cubic()` refuse out-of-plane shear strains (`yz`, `xz`) when slab electrostatics is active.
- **D3(BJ) stress smoothness:** `loupdft.dispersion` wraps `simple-dftd3`; D3 forces agree with finite differences to $10^{-9}\ \mathrm{Ha/Bohr}$, but `simple-dftd3`'s coordination-number cutoff introduces strain roughness of $7 \times 10^{-4}$ to $4 \times 10^{-3}$ relative to the analytic virial (`PLAN.md` §8).

## Plane-wave electronic-structure features not built

| Area | Status / what is missing |
| --- | --- |
| **Hubbard DFT+U** | Dudarev's DFT+U with `"atomic"` ($S\phi$) and `"ortho-atomic"` projectors is built for NC, US, and PAW (energy, forces, stress). **Not built:** Wannier or `"norm-atomic"` projectors, inter-site DFT+U+V, and Hubbard background shells. |
| **Plane-wave functionals & spin** | **Not built:** hybrid functionals in plane waves (exact exchange lives in the molecular GTO/TenXC engine), spin-orbit coupling (SOC), and non-collinear magnetism. |
| **Built-in MD driver** | **Not built:** LoupDFT does not ship a standalone MD integrator; drive dynamics through ASE (`loupdft.calculator.LoupDFT`) with `restart_xl` / `restart_xl_steps` for dissipative XL-BOMD. |
| **Blueprint performance items** | **Not built or opt-in only:** device Ewald sum (host OpenMP once per geometry), pruned/fused transforms for meta-GGA stress (uses library FFTs), G-shell blocking of Ozaki-II GEMMs, BF16x9 datacenter Blackwell dispatch, Householder tier 3 in the orthogonalization ladder (3 tiers built), ML-initialized density (`ELECTRAFI`/`AugNet`), and default-on CUDA Graphs (`cuda_graphs` is opt-in, 0–2.6% gain due to host reads between eigensolver steps). Real-space projectors (`rs_projectors`) are opt-in NC $\Gamma$-only and ~10× slower than reciprocal GEMMs on Si64/Si216. |
| **Large PAW regimes & hard slabs** | Full 80 GB PAW benchmark regimes from the blueprint have not been run at full size (only reduced cells on 20 GB cards); hard metallic slabs such as Pt(111)+CO can still require > 30 SCF iterations even with LDOS preconditioning (`PLAN.md` §11). Full 96-element ACWF Tier 5 verification has not been run (72/96 elements present in local tables; 22 equations of state run at full ACWF k-mesh). |

## Molecular GTO, nuclear gradients, and NMR limits

- **Closed-shell only (`NativeRKS` and GIAO NMR):** `loupdft.gto_scf.NativeRKS` and `loupdft.molecular_nmr` support restricted closed-shell molecules (`mol.spin == 0`) with HF, LDA, PBE, and PBE0. Unrestricted / open-shell molecular SCF, range-separated hybrids in GIAO NMR, and meta-GGA GIAO XC kernels are not implemented.
- **Analytic nuclear gradients (`NativeRKS.nuc_grad`):** Built strictly for dense DF-RKS (`fit_method="dense"`, `k_method="df"`). COSX and LDF energy surfaces do not have analytic nuclear gradients; `loupdft.molecular_opt.NativeCalculator` enforces dense DF accordingly. Three-center Rys integral accuracy (~$10^{-11}$ relative) accumulates to ~$10^{-8}\ \mathrm{Ha}$ jitter in $J$ on large molecules (such as caffeine) — negligible for geometry optimization and NMR, but visible in tiny-step finite-difference checks (`PLAN.md` §16).
- **Crystal GIPAW NMR (`System.nmr`):** Supports single-spin (non-spin-polarized), complex-wavefunction calculations on GIPAW-enabled NC, US, or PAW (`paw_as_gipaw`) UPF v2 sets. Spin-polarized crystal NMR is not built.

## TenXC functional limits

TenXC v3 (`loupdft/tenxc.py`, `plans/tenxc-v3.md`) is an **experimental, opt-in post-SCF electronic-energy model**:

- **Scope:** Post-SCF energy only — **no nuclear forces/gradients**, no bundled neural XC residual (only an optional user callback `neural_xc_hook`), no attached D3/D4 dispersion, and no general multi-electron open-shell solver (closed-shell and 1-electron systems only).
- **Screening gate failed — `TenXC.screened` remains opt-in:** On a preregistered fresh 11-reaction panel (27 systems across six GMTKN55 families: FH51, TAUT15, INV24, ADIM6, RG18, PNICO23 at `def2-TZVP`), `TenXC.screened` lowered mean MAE slightly (`1.672 -> 1.645 kcal/mol`) while raising the worst absolute error (`3.691 -> 4.016 kcal/mol`) and inversion-barrier MAE (`2.876 -> 3.225 kcal/mol`), with both parent and screened models underbinding all four non-covalent reactions (`plans/tenxc-v3.md` §1.1). Because mean improvement did not establish broad generalization, screening is strictly opt-in.
- **Fixed approximations in `TenXC.screened`:** Evaluates on stored dense tensors (`def2-universal-jkfit`, `lr_prune=1e-6`, fixed 20 frequency / 10 Laplace nodes) with no direct/COSX fitting, no exchange rings, no $\kappa$ regularization, no automatic even-tempered auxiliary substitution on near-singular overlaps, and no exact total uniform-gas identity. Whole-shell pivoted-Cholesky pruning (`lr_prune`) can change discontinuously with molecular geometry (not suitable for smooth potential-energy surfaces).
- **Quadrature & basis convergence:** Active-gap quadrature reduces errors dramatically on moderate gap ratios, but very broad excitation spectra (gap ratios $\ge 10^4$) require increasing node counts beyond the fixed 10-node Laplace budget of `TenXC.screened`. Finite basis sets exhibit BSSE; no complete-basis extrapolation or counterpoise correction is applied automatically.

## AMD ROCm / HIP port

!!! warning "Unverified on AMD hardware"
    `tools/build_hip.sh` compiles and links under ROCm 7.2+ (`gfx90a`, `gfx942`, `gfx1100`). A cold-start Pt(111)+H calculation on an MI210 reported rank loss in the mixed LOBPCG tail. The [double-precision restart](guide/solvers-and-mixing.md) still needs verification on that hardware. Numerical parity on AMD remains unverified (`PLAN.md` §13.5).

Items requiring AMD hardware validation before relying on HIP:

1. End-to-end numerical parity of `libloupdft.so` against CUDA and Quantum ESPRESSO on MI200/MI300 (wave64) and RDNA3 (wave32).
2. Verification of the rocSOLVER backend (`dense_solver_rocm.cu`) argument ordering, eigenvector layouts, `rocblas_int` info arrays, and rocBLAS workspace pooling outside the arena's accounting.
3. hipFFT user work areas (`auto_allocation = false`), strided `x`-line pruned plans, and runtime kernel compilation cost.
4. HIP graph capture behavior in `Hamiltonian::apply_graph` (falls back to eager launches if capture fails).
5. Performance tuning: no cuBLAS FP64 emulation (CDNA uses native FP64), 108×108 93 KiB shared-memory plane falls back on 64 KiB LDS CDNA cards, and roughly one third of generated `fused_x` kernels on CDNA (two thirds on RDNA3) still spill VGPRs on long double-precision `x` lines.

## Multi-GPU and distributed execution limits

- **No MPI and no multi-node execution.** Multi-GPU execution is restricted to a single host process on one machine across NVIDIA GPUs for selected plane-wave SCF, crystal GIPAW NMR, and explicit TenXC correlation splits.
- **TenXC `response_gpus` placement constraints (`plans/tenxc-v3.md` §14):**
    - SCF and all stored dense fits remain on the first listed GPU ordinal; only post-SCF correlation frequency/Laplace legs are distributed across ranks.
    - Explicit placement requires an **in-core** transition tensor on each worker (no streaming or lower-precision fallback), reserving at least $\max(1\ \mathrm{GiB}, 10\%)$ per card and excluding pooled arenas from free-memory preflight.
    - Valid rank count is 1–1024 with at least one quadrature node per rank in **every** leg (at most 10 ranks for `TenXC.screened`).
    - Explicit `response_gpus` excludes exchange rings (`xring != "none"`); multi-rank execution additionally excludes custom Ozaki slices and `LOUPDFT_GTO_GEMM_EMU`.
- **Measured scope on `main`:** Single-card colocated multi-rank tests verify partitioning arithmetic for TenXC `response_gpus` and crystal NMR rank-local fields on `main`, not physical multi-card scaling (`PLAN.md` §15.3). Separate 4× A100 multi-GPU scaling measurements from the active `mgpu-scaling-16b` branch are clearly labeled in [Multi-GPU & ROCm/HIP](guide/multi-gpu-and-rocm.md) and [Performance Benchmarks](benchmarks.md).

## License

LoupDFT is licensed under the **MIT License** (Copyright &copy; 2026 Fabian Zwingel), as recorded in [`LICENSE`](https://github.com/FZWINGEL-UBT/LoupDFT/blob/main/LICENSE) at the repository root (`PLAN.md` §6). No third-party code is bundled in the repository; optional runtime/test dependencies (`simple-dftd3`, `pyscf`, `spglib`, `ase`, `basis_set_exchange`) are imported as independent packages under their own licenses.
