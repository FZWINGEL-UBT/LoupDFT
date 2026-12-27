# Limitations & Roadmap

LoupDFT is research software under active development. Every feature that *is* claimed has an explicit oracle gate ([Oracle Verification](verification.md)); this page documents what is **not** built, what lacks an external oracle, and the known numerical, scaling, and hardware boundaries compiled from `README.md`, `PLAN.md`, `plans/tenxc-v3.md`, and `docs/PAPER_SOURCES_SOLVATION.md`.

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
| **Plane-wave exact exchange & hybrids** | Frozen periodic EXX (`System.exx`), periodic GKS, and Periodic `TenXC v4–v7.2` (`System.tenxc_v7()` / `tenxc_v7_tm()`, `System.tenxc_v6()`, `System.tenxc_v5()`, including `SEX-1shot`, Bloch-ISDF `Full-PGG`, DDH screening, G-space LR-dRPA/xring, `MR-OS-Ring`, `rVV10`, `nspin=2`, smearing, NLCC, and insulating analytic `System.tenxc_v7_forces_and_stress()`) are built on norm-conserving pseudopotentials with full uniform k-meshes ([TenXC Functional](tenxc.md)). **Not built:** analytic forces/stress for open-shell/metallic/SEX-1shot/MR-OS-Ring periodic TenXC or conventional plane-wave hybrids, ultrasoft/PAW or multi-GPU periodic SCF/v7, k-point symmetry reduction inside periodic EXX/TenXC, or standalone conventional plane-wave hybrid SCF (e.g., HSE06/PBE0 relaxations). |
| **Spin, relativity & excited states** | **Not built:** spin-orbit coupling (SOC), non-collinear magnetism, and TDDFT / excited-state response. |
| **Built-in plane-wave MD driver** | **Not built:** LoupDFT does not ship a standalone plane-wave MD integrator; drive periodic dynamics through ASE (`loupdft.calculator.LoupDFT`) with `restart_xl` / `restart_xl_steps` for dissipative XL-BOMD. (For molecular QM/MACE, `loupdft.qmml.CoupledQMMLMD` provides Velocity-Verlet NVE and BAOAB Langevin NVT.) |
| **Blueprint performance items** | **Not built or opt-in only:** device Ewald sum (host OpenMP once per geometry), pruned/fused transforms for meta-GGA stress (uses library FFTs), G-shell blocking of Ozaki-II GEMMs, BF16x9 datacenter Blackwell dispatch, Householder tier 3 in the orthogonalization ladder (3 tiers built), ML-initialized density (`ELECTRAFI`/`AugNet`), and default-on CUDA Graphs (`cuda_graphs` is opt-in, 0–2.6% gain due to host reads between eigensolver steps). Real-space projectors (`rs_projectors`) are opt-in NC $\Gamma$-only and ~10× slower than reciprocal GEMMs on Si64/Si216. |
| **Large PAW regimes & hard slabs** | Full 80 GB PAW benchmark regimes from the blueprint have not been run at full size (only reduced cells on 20 GB cards); hard metallic slabs such as Pt(111)+CO can still require > 30 SCF iterations even with LDOS preconditioning (`PLAN.md` §11). Full 96-element ACWF Tier 5 verification has not been run (72/96 elements present in local tables; 22 equations of state run at full ACWF k-mesh). |

## Molecular GTO, solvation, QM/MACE, and NMR limits

- **Single-GPU restriction on `NativeUKS`:** Both closed-shell (`NativeRKS`) and open-shell (`NativeUKS`) support HF, LDA, PBE, PBE0, `r2SCAN`, `r2SCAN0`, `r2SCAN50`, and Dobson current-dependent `c-` variants, plus GPU implicit solvation (`ImplicitSolvent`) and polarizable embedding (`Embedding`). However, `NativeUKS` is currently **single-GPU only** (`len(gpus) > 1` raises `NotImplementedError`) and does not support `neural_xc_hook`. Multi-GPU molecular DF SCF and GPU-CPHF GIAO cover closed-shell `NativeRKS` only.
- **Analytic nuclear gradients (`nuc_grad`):** Built for **single-GPU dense DF** (`fit_method="dense"`, `k_method="df"`, no `k_local`, no `neural_xc_hook`) across both closed-shell `NativeRKS` and open-shell `NativeUKS`, including implicit solvation (SwIG PCM/SMD, ddCOSMO/ddPCM) and static/Thole/variational-polarizer embedding (`nuc_grad(return_mm=True)`). **Limits:**
    - COSX and LDF energy surfaces do not have analytic nuclear gradients (`loupdft.molecular_opt.NativeCalculator` enforces single-GPU dense DF accordingly).
    - GPU grid XC gradients (`GtoGrid::xc_grad` / `xc_grad_uks`) currently cover LDA and GGA functionals (**HF, LDA, PBE, PBE0**), not meta-GGA (`r2SCAN`) nuclear gradients yet.
    - Three-center Rys integral accuracy ($\sim 10^{-11}$ relative) accumulates to $\sim 10^{-8}\ \mathrm{Ha}$ jitter in $J$ on large molecules (such as caffeine) — negligible for geometry optimization and NMR, but visible in tiny-step finite-difference checks (`PLAN.md` §16).
- **Paramagnetic NMR (`pnmr_shielding`):** Implements the non-relativistic / scalar-ECP Kurland–McGarvey Curie approximation ($\boldsymbol{\sigma}^{\text{orb}} + \boldsymbol{\sigma}^{\text{FC}}(T) + \boldsymbol{\sigma}^{\text{SD}}(T)$) using isotropic free-electron $g_e$ or a user-supplied $3\times 3$ `g_tensor` ([Solvation & QM/MACE Sources](PAPER_SOURCES_SOLVATION.md)). **Two-component relativistic spin-orbit $\Delta\mathbf{g}$ shifts and zero-field splitting (ZFS for $S \ge 1$) are not computed internally.**
- **Crystal GIPAW NMR (`System.nmr`):** Supports single-spin (`nspin=1`), closed-shell insulators on GIPAW-enabled NC, US, or PAW (`paw_as_gipaw`) UPF v2 sets. Spin-polarized crystal GIPAW NMR and slab-electrostatics crystal NMR are not built. Recompute any earlier $\Gamma$-containing GIPAW results on species with nonlocal $p$ projectors (the zero-momentum velocity contribution was restored in `ab9f261`, `PLAN.md` §15.7).
- **QM/MACE coupling (`loupdft.qmml`):** Requires `loupmd` installed separately (lazily imported at runtime, never linked against `libloupdft.so`). `PolarMacePolarizer` refuses `MACE-POLAR-1-S` ($l_{\max}=0$, monopole-only) by default; use `MACE-POLAR-1-M` or `-L`. Because `MACE-POLAR-1` runs in FP32, Mode B NVE SCF convergence must honor the FP32 energy floor (`PolarMacePolarizer.recommended_conv_tol_ha()`).

## TenXC v11 & v10: scope and alternatives { #tenxc-v10-scope }

Use [v11 / v10](tenxc.md) for **absolute orbital shieldings** (`xc="tenxc-v11"` or `xc="tenxc-v10"`) and **correlated energies** (`TenXCV7.v10`) of closed-shell, all-electron molecules in vacuum on one GPU. A charge is allowed if the electron count remains even and the state is closed shell. Neither an explicit mixed basis nor a probe changes these restrictions.

| If you need… | Use or check… |
| --- | --- |
| Absolute ¹H (especially O–H / N–H) | `xc="tenxc-v11"` halves ¹H MAE vs `v10/pcSseg-2` at `2.72×` faster runtime (partly via C–H bias cancellation), but uniform `v10/pcSseg-3` remains better on O–H / N–H protons (`0.053` vs `0.089 ppm`) and avoids v11's heavy-site basis-mismatch shifts (such as carbonyl `¹⁷O` and `H₂S/³³S`). |
| A chemical shift | Supply a consistent reference and consider geometry, environment and averaging. The returned `iso` is a shielding. No shift calibration or Dobson current correction is included. |
| Open shells, ECPs, solvent, embedding or temperature-dependent Curie terms | Select a compatible [molecular NMR method](guide/nmr.md#supported-functionals-bases-and-backends). These are not v10 options. |
| Molecular nuclear gradients or periodic forces and stress | See the supported presets below. v10 has neither nuclear gradients (even SCF-only) nor a periodic implementation. |
| Lower memory use | Check a smaller orbital basis and validate it for your observable. The common fit must be uncompressed; tensor hypercontraction and distributing the response over GPUs are not available. |

## TenXC functional limits (Molecular v3–v8 & Periodic v4–v8)

Molecular (`TenXCV7.v8`, `TenXCV7.v8_tm`, `TenXCV7.v7_2`, `TenXCV7.v7_1`, `TenXCV7.v7_2_tm`, `TenXCV7.v7_1_tm`, `TenXC.v6`, `TenXC.v4`, `TenXC.screened`) and periodic (`System.tenxc_v7`, `System.tenxc_v7_tm`, `System.tenxc_v6`, `System.tenxc_v5`) engines provide fifth-rung GPU energies, analytic molecular GIAO/hyperfine/pNMR shielding (dense RI & Theorem-3 AO-LS-THC), molecular analytic nuclear gradients (dense RI & smooth $C^\infty$ AO-LS-THC), and production periodic analytic forces & 6-component Cauchy stress:

- **Nuclear forces & stress boundaries:**
    - *Built:* Dense-RI molecular analytic nuclear gradients for `TenXC.v6` (`loupdft/tenxc_grad.py`, RKS & UKS) and `TenXC v7.2`/`v8` (`loupdft/tenxc_v7_grad.py`, Tier-1 RKS/UKS & complete Iso-PGG/Full-PGG Tier-2 RKS across `mr_mode="diff"|"ring"|"ring_diff"|"log_rpa"|"none"`, both dense RI and smooth $C^\infty$ AO-LS-THC, including GPU implicit solvation `ImplicitSolvent` and polarizable/static/ML `Embedding` with `return_mm=True` and gauge-invariant correlated GIAO NMR); periodic `System.tenxc_v7_forces_and_stress()` covering closed-shell and open-shell spin-polarized (`nspin=1/2`), `r2SCAN`, `NLCC`, `real_gamma=0/1`, `SEX-1shot` (exact coupled-perturbed Sternheimer Z-vector), `Full-PGG` (Bloch-ISDF & exact-FFT), `Iso-PGG`, `PGG+UEG`, `dRPA`, and zero-$\sigma^2$ `MR-OS-Ring` (all verified `< 1.6e-7 Ha/Bohr` & `< 3.5e-8 Ha/Bohr³` vs. central FD).
    - *Not built:* UKS Tier-2 `TenXCV7` nuclear gradients (fails closed cleanly with `NotImplementedError` rather than silently dropping `mr_mode`/`unpaired_sosex` derivatives), and periodic forces/stress for finite-temperature metallic smearing (`smearing != "none"`) or iterated `SEX-SCF` (`sex_mode="scf"`).
- **Molecular `TenXCV7` notes:** Default `minao` DIIS can trap high-symmetry open-shell 3d-TM complexes in excited $d$-states; pass a semilocal warm-start via `tx.kernel(dm0=dm_pbe)`. Uncompressed `lr_compress=0.0` is required for `TenXCV7` GIAO NMR and nuclear gradients. On the ultra-strict blind promotion gate, `TenXCV7.v8()` delivers substantial net improvements over `v7_2` (`-14.6%` Blind-15 GMTKN55 WTMAD-2 `4.446 -> 3.797`, `-58.5%` `W4-11*` CBS, `-22.1%` Blind 3d-TM, `-10.8%` `¹H` NMR) while shifting the 3-subset `barriers` family slightly (`4.33 -> 4.55 kcal/mol`, `PX13 +0.54`) and keeping Blind Heavy-14 NMR essentially flat (`7.36 -> 7.66 ppm`, `p=0.81`); both `TenXCV7.v8()`/`v8_tm()` and `TenXCV7.v7_2()`/`v7_2_tm()` remain first-class presets.
- **Periodic `System.tenxc_v7()` notes:** Unresummed $\sigma^2 = 4.0$ `OS-MP2_diff` is intentionally excluded from periodic solids (falsified on 3d metals/cathodes); use pure LR-only `System.tenxc_v7()` (v8 default `a_sr=0.0`, native Level-1/Level-2 IBZ+ISDF `5×–8×` acceleration with `symmetry=True` supported directly) or zero-$\sigma^2$ `System.tenxc_v7_tm()` (with damped Pulay `sex_mode="scf", max_sex_iter=5, sex_beta_w=0.5` on strongly polarizable open-shell cathodes such as `CoO2` and `Mn2O4`). Requires single-GPU norm-conserving pseudopotentials and reciprocal-space projectors.
- **Molecular `TenXC.v4` opt-in controls & caveats:**
    - Default `kappa=0.0` and `sr_corr="drpa"` remain optimal on main-group GMTKN55 subsets (such as DARC/BHPERI). Small-gap multireference 3d-TM organometallics (e.g., $\mathrm{Fe(CO)_5}$) benefit from opt-in `kappa=1.45` (and `kappa_mp2` in correlated GIAO-TenXC NMR); diffuse anions (`G21EA`) or `xring="sosex"|"axk"` runs can pass opt-in `sr_corr="sr_pbe"` to remove the local UEG beyond-dRPA tail penalty.
    - No bundled neural XC residual (only an optional user callback `neural_xc_hook`), no attached D3/D4 dispersion (native GPU VV10 is available via `vv10_scale`), and finite basis sets exhibit BSSE (no automatic CBS extrapolation or counterpoise correction).
- **Legacy `TenXC.screened` (v3) remains opt-in:** On a preregistered fresh 11-reaction panel (27 systems across six GMTKN55 families at `def2-TZVP`), `TenXC.screened` lowered mean MAE slightly (`1.672 -> 1.645 kcal/mol`) while raising the worst absolute error (`3.691 -> 4.016 kcal/mol`) and inversion-barrier MAE (`2.876 -> 3.225 kcal/mol`, `plans/tenxc-v3.md` §1.1). It evaluates closed-shell molecules only on stored dense tensors (`def2-universal-jkfit`, `lr_prune=1e-6`, fixed 20 frequency / 10 Laplace nodes); whole-shell `lr_prune` can vary discontinuously with geometry, and very broad gap ratios ($\ge 10^4$) require larger quadrature budgets.
- **Periodic `System.tenxc_v5()` / `tenxc_v4()` limits:**
    - Single-GPU resident wavefunctions only (no multi-GPU or `k_window`), norm-conserving pseudopotentials with reciprocal-space projectors only (no US/PAW or real-space projectors), and full uniform k-meshes (`symmetry=False`).
    - On narrow-gap correlated oxides whose semilocal parent is a false metal (such as cubic $\mathrm{LiMn_2O_4}$), pass opt-in `ddh_escape_false_metal=True` or `ddh_init_alpha=0.20` (`ddh_escape_false_metal` is `False` by default).

## AMD ROCm / HIP port

!!! warning "Hardware parity pending on AMD GPUs"
    `tools/build_hip.sh` compiles and links cleanly under ROCm 7.2+ (`gfx90a`, `gfx942`, `gfx1100`), and `tools/package_rocm_nmr.sh` verifies `ldd -r`, audits CDNA register/scratch usage, and packages a self-contained MI210 verification bundle (`loupdft_solv_nmr_rocm.zip`) with `run_mi210_verify.py`. However, end-to-end numerical parity on AMD hardware remains pending (`PLAN.md` §13.5), including verifying the mixed-LOBPCG double-precision restart (`6e2a676`, triggered by a cold-start Pt(111)+H rank loss on an MI210).

Items requiring AMD hardware validation before relying on HIP:

1. End-to-end numerical parity of `libloupdft.so` against CUDA and Quantum ESPRESSO (plane-wave, molecular GTO, solvation, and GIAO/pNMR via `loupdft_solv_nmr_rocm.zip`) on MI200/MI300 (wave64) and RDNA3 (wave32).
2. Verification of the rocSOLVER backend (`dense_solver_rocm.cu`) argument ordering, eigenvector layouts, `rocblas_int` info arrays, and rocBLAS workspace pooling outside the arena's accounting.
3. hipFFT user work areas (`auto_allocation = false`), strided `x`-line pruned plans, and runtime kernel compilation cost.
4. HIP graph capture behavior in `Hamiltonian::apply_graph` (falls back to eager launches if capture fails).
5. Performance tuning: no cuBLAS FP64 emulation (CDNA uses native FP64), 108×108 93 KiB shared-memory plane falls back on 64 KiB LDS CDNA cards, and roughly one third of generated `fused_x` kernels on CDNA (two thirds on RDNA3) still spill VGPRs on long double-precision `x` lines.

## Multi-GPU and distributed execution limits

- **Single-node multi-GPU only (no MPI, no multi-node):** Multi-GPU execution runs within a single host process on one machine across NVIDIA GPUs (via dynamically loaded NCCL or CUDA peer copies) for plane-wave SCF, crystal GIPAW NMR, closed-shell molecular DF SCF / GPU-CPHF GIAO NMR, and explicit TenXC `response_gpus` splits.
- **Molecular multi-GPU capacity envelope (`PLAN.md` §15.45):**
    - Physical 1–4× NVIDIA A100 SXM4 80 GB scaling covers dense PBE0 GIAO up to `Ala4 / pcSseg-3` (2238 AO, 22.92 GiB/card peak on 4 GPUs) and `Ala8 / pcSseg-2` (2064 AO, 3865 aux, 36.00 GiB/card on 4 GPUs; 1 card requires 84.83 GiB fully resident or host work).
    - **`Ala8 / pcSseg-3` (4338 AO) exceeds the 4× 80 GB resident capacity envelope:** the preflight planner refuses allocation before launch (**110.25 GiB/rank requested** vs. **70.73 GiB available** after reserves — a clean preflight refusal, not an OOM crash).
- **Strict large-basis multi-GPU energy gate (`single_switch=None`):** On `Ala4 / pcSseg-3`, incremental FP32-assisted SCF (`single_switch=1e-4` or `1e-5`) meets the GIAO shielding gates (`0.001 ppm` isotropic, `0.002 ppm` per element) but shows `2.05e-10`–`3.26e-10 Ha` cross-rank energy spread (`PLAN.md` §15.45). When strict `< 1e-10 Ha` cross-rank energy parity is required on large basis sets, pass `scf_options={"single_switch": None}` (`1.19e-11 Ha` max pairwise difference across 1/2/4 GPUs, `< 0.000393 ppm` tensor difference).
- **TenXC `response_gpus` placement constraints (`plans/tenxc-v3.md` §14):**
    - SCF and all stored dense fits remain on the first listed GPU ordinal; only post-SCF correlation frequency/Laplace legs are distributed across ranks.
    - Explicit placement requires an **in-core** transition tensor on each worker (no streaming or lower-precision fallback), reserving at least $\max(1\ \mathrm{GiB}, 10\%)$ per card and excluding pooled arenas from free-memory preflight.
    - Valid rank count is 1–1024 with at least one quadrature node per rank in **every** leg (at most 10 ranks for `TenXC.screened`).
    - Explicit `response_gpus` excludes exchange rings (`xring != "none"`) and canonical OS+SS MP2 (`mp2_exact=True`, locked by `TenXC.v4`), restricting `response_gpus` to `TenXC.screened` or custom `TenXC(..., mp2_exact=False, xring="none")` runs; multi-rank execution additionally excludes custom Ozaki slices and `LOUPDFT_GTO_GEMM_EMU`. Single-card colocated tests verify partitioning arithmetic on `main`, while physical 4× A100 multi-GPU scaling is verified directly on `main` for plane-wave SCF, crystal GIPAW NMR, and molecular DF SCF/GIAO NMR ([Multi-GPU & ROCm/HIP](guide/multi-gpu-and-rocm.md), [Performance Benchmarks](benchmarks.md)).

## License

LoupDFT is licensed under the **MIT License** (Copyright &copy; 2026 Fabian Zwingel), as recorded in [`LICENSE`](https://github.com/FZWINGEL-UBT/LoupDFT/blob/main/LICENSE) at the repository root (`PLAN.md` §6). No third-party code is bundled in the repository; optional runtime/test dependencies (`simple-dftd3`, `pyscf`, `spglib`, `ase`, `basis_set_exchange`, and lazily imported `loupmd` in `loupdft.qmml`) are imported as independent packages under their own licenses.
