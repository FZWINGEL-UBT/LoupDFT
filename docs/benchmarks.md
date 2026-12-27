# Accuracy & Performance Benchmarks { #performance-benchmarks }

[TenXC v11 & v10 shielding benchmark](#tenxc-v10-basis-comparison) · [Plane-wave SCF](#plane-wave-cold-scf-rtx-4000-ada-20-gb) · [GIPAW and GIAO](#crystal-gipaw-molecular-giao-nmr-solvation-qm-mace)

The shielding comparison reports **errors against calculated references**. Performance tables elsewhere on this page report measured wall times, not roofline projections or cross-GPU extrapolations. Compare only like methods, inputs and hardware.

---

## Plane-Wave Cold SCF (RTX 4000 Ada, 20 GB)

Measured on one NVIDIA RTX 4000 Ada (`sm_89`, 20 GB), cold start SCF converged to `1e-9 Ha/atom` (mixed precision with FP64 convergence verification; medians of five starts, 29 Nov 2026, `6afb0ce` defaults; `README.md`, `PLAN.md` §9):

| System | Basis & Grid | PBE (s) | r²SCAN (s) |
| --- | --- | ---: | ---: |
| Si, 64 atoms, $\Gamma$ | 153 bands, 23.6k PWs, $72^3$ | **0.78** | **0.90** |
| Si, 216 atoms, $\Gamma$ | 518 bands, 79.5k PWs, $108^3$ | **9.8** | **10.2** |
| LiF, 64 atoms, $\Gamma$ (30 Ha cutoff) | 192 bands, 27.6k PWs, $75^3$ | **1.18** | **1.50** |
| Li, 54 atoms, $\Gamma$ (metal) | 97 bands, 31.6k PWs, $80^3$ | **0.72** | — |
| Si, 8 atoms, $3 \times 3 \times 3$ mesh (symmetry) | irreducible k-points | — | **0.30** |
| Si, 2 atoms, $8 \times 8 \times 8$ mesh (29 k-points) | 8 bands, 754 PWs, $25^3$ | — | **0.10** |

**Forces and stress of a converged cell** (`forces_and_stress()`, one call sharing common terms, RTX 4000 Ada, `5241cd1` / `0a25d90`):

- 64-atom cells: `0.044 s` (Si64 PBE), `0.078 s` (Si64 r²SCAN), `0.081 s` (LiF64 PBE), `0.157 s` (LiF64 r²SCAN), `0.047 s` (Li54 PBE).
- Si216 PBE: `1.02 s` native FP64 → **`0.36 s`** with per-product cuBLAS FP64 emulation (`0a25d90`).

---

## A100-SXM4-40GB vs. Quantum ESPRESSO 7.6 GPU

Same-host comparison on one Colab NVIDIA A100-SXM4-40GB (`sm_80`, 12 Cascade Lake vCPUs, 29 Nov 2026; `PLAN.md` §9):

- **Baseline:** Quantum ESPRESSO 7.6 (`--with-gpu=cuda --with-cuda-cc=80`, NVIDIA HPC SDK 25.11 / CUDA 13.0, `K_POINTS gamma`, best mixing and `diago_david_ndim=4` per cell).
- **LoupDFT:** `f5056f0` (`sm_80`; Si216 re-run at `6afb0ce`).
- **Protocol:** Displaced cells (`0.05 Bohr` per coordinate), identical pseudopotentials and cutoffs, PBE. Each code's force error was calibrated against its own tightly converged run, and QE was timed at its loosest `conv_thr` matching LoupDFT's force accuracy.

| Displaced Cell | LoupDFT SCF (fastest setting) | QE 7.6 GPU SCF (fastest setting) | SCF Speedup | Whole-Call Speedup (setup + SCF + forces + stress) |
| --- | --- | --- | ---: | ---: |
| Si64 PBE | **0.43 s** (defaults / `fft_coop=2`) | 1.32 s (`TF`, $\beta=0.7$, `1e-10`) | **3.09×** | **3.57×** |
| LiF64 PBE | **0.63 s** (`mix_kerker_q0=0, mix_alpha=0.6`; defaults `0.74 s`) | 1.54 s (`plain`, $\beta=0.4$, `1e-13`) | **2.46×** | **3.13×** |
| Li54 PBE | **0.34 s** (defaults within 1%) | 1.21 s (`local-TF`, $\beta=0.7$, `1e-11`) | **3.52×** | **4.03×** |
| Si216 PBE | **4.14 s** (`nbands=486`; defaults `5.84 s`) | 8.06 s (`local-TF`, $\beta=0.7$, `1e-9`) | **1.95×** | **2.15×** |

### Asymmetric Slab Electrostatics vs. Quantum ESPRESSO 7.6 CPU (`PLAN.md` §18)

Measured 12 Dec 2026 (`4492b70`): `murphy` **1× RTX 4000 Ada** (`sm_89`, 130 W) vs. `leto` **24–25 physical cores Xeon w7-2595X** (MKL + MPI). Under `tefield=.true.`, QE 7.6 disables all crystal symmetry (`nsym=1`), whereas LoupDFT preserves the $z$-fixing in-plane subgroup ($C_{3v}$, `nsym=6`):

| Slab System & Mode | QE 7.6 CPU (24–25 Xeon cores) | LoupDFT GPU (1× RTX 4000 Ada) | Notes / Speedup |
| --- | --- | --- | --- |
| 4L $(2\times 2)$ `Au(111)+CO` NC, `3×3×1`, 3D PBC ($L_z=38$) | `20.87 s` (`nsym=6, nk=3`, `-np 24 -nk 3`) | **`19.29 s`** (`1e-9/1e-7`) | 18 atoms, 314 $e^-$, `ecut=22 Ha`, PBE, MV `0.015 Ha` |
| 4L $(2\times 2)$ `Au(111)+CO` NC, `3×3×1`, Dipole ($L_z=38$) | `47.69 s` (`-nk 3`) / `22.78 s` tuned (`-np 25 -nk 5`, `nsym=1, nk=5`, force err `3.60e-6`) | **`19.04 s`** (`1e-8/1e-6`, err `2.50e-6`, `nsym=6, nk=3`); `21.07 s` (`1e-9/1e-7`, err `8.2e-7`) | `< 0.1%` dipole overhead vs 3D; built-in work functions `5.06 / 4.66 eV` |
| 4L $(2\times 2)$ `Au(111)+CO` NC, **`6×6×1`**, Dipole ($L_z=38$) | `108.34 s` tuned (`-np 24 -nk 6`, `nsym=1, nk=20`; `135.6 s` at `-np 20 -nk 20`) | **`37.11 s`** (`nsym=6, nk=7`, tight `1e-9/1e-7`) | **2.92× faster** (1 GPU vs 24 Xeon cores); work functions `5.07 / 4.62 eV` |
| 4L $(2\times 2)$ `Au(111)+CO` NC, `3×3×1`, 2D truncation ($L_z=52$) | `27.45 s` (incl. 2D stress) | **`25.25 s`** (`1e-9/1e-7`, incl. 2D stress) | Work functions `5.09 / 4.75 eV` |
| 4L $(2\times 2)$ `Au(111)+O` PAW (JTH 1.1), `3×3×1`, 3D PBC ($L_z=36$) | `17.60 s` | `25.08 s` (`1e-9/1e-7`) | 17 atoms, 182 $e^-$, `ecut=20/120 Ha`, `nbnd=108` |
| 4L $(2\times 2)$ `Au(111)+O` PAW, `3×3×1`, Dipole ($L_z=36$) | `35.81 s` (`-nk 3`) / `22.52 s` tuned (`nsym=1, nk=5`, force err `1.63e-5`) | **`21.73 s`** (`1e-8/1e-6`, err `7.23e-6`, `nsym=6, nk=3`); `26.31 s` (`1e-9/1e-7`, err `4.3e-7`) | Built-in work functions `5.04 / 5.70 eV` |
| 4L $(2\times 2)$ `Au(111)+O` PAW, `3×3×1`, 2D truncation ($L_z=48$) | `23.94 s` (incl. 2D stress) | `31.98 s` (`1e-9/1e-7`, incl. 2D stress) | Work functions `5.06 / 5.73 eV` |

!!! note "Earlier desktop CPU comparison"
    Against Quantum ESPRESSO 7.5 on 16 cores of a Core Ultra 7 270K Plus (MPI, OpenBLAS 0.3.29, `K_POINTS gamma`) at equal force accuracy, an earlier LoupDFT build (`4693921`) on an RTX 4000 Ada was ~2× faster on Si64 (`2.1–2.5 s` vs `4.8 s`), LiF64 (`1.63 s` vs `3.5 s`), and Si216 (`27.6 s` vs `66 s` at QE's looser threshold), and slower on 8-atom cells (`PLAN.md` §9).

---

## Precision Schedule, Fused FFT & Mixing Ablations

On consumer and workstation GPUs such as the RTX 4000 Ada, native FP64 GEMM throughput (~`0.34 TFLOP/s`) is roughly 35× slower than FP32 (~`12 TFLOP/s`). The progression below shows each algorithmic layer on **Si64 PBE (cold start, RTX 4000 Ada)** at identical converged energies (`-251.9619959200 Ha` to `1e-10 Ha`, `PLAN.md` §9):

| Stage / Optimization | Commit | Si64 PBE SCF (s) |
| --- | --- | ---: |
| LOBPCG, pure FP64 throughout | baseline | 34.0 |
| FP32 start + FP64 LOBPCG finish | `fc3e9e7` | 20.7 |
| FP32 start + mixed LOBPCG finish (complex) | `25c7112` | 7.43 |
| Potential-difference $HX$ update + corrected deflation | `03910eb` | 6.21 |
| Real $\Gamma$-point wavefunctions (half sphere, 2 bands/FFT) | `cec27c9` | 3.28 |
| FP32 Rayleigh–Ritz solve for real wavefunctions | `70d279a` | 2.98 |
| Pruned y-z slab transforms over occupied sticks | `ead27e4` | 2.59 |
| Generated register x-FFT fused with $V_{\text{loc}}\psi$ | `3202753` | 2.27 |
| Search directions, host LAPACK, tail rotations, automatic Kerker | `6afb0ce` | **0.78** |

### Complex-k Fused Register Transforms (`68c12b2`, RTX 4000 Ada)

| System (Complex Wavefunctions) | Library cuFFT (s) | Fused Register x-FFT (s) | Time Saved |
| --- | ---: | ---: | ---: |
| Si2, $8 \times 8 \times 8$ mesh, PBE | 0.114 | 0.103 | 10% |
| Si2, $8 \times 8 \times 8$ mesh, r²SCAN | 0.195 | 0.146 | 25% |
| LiF8, $2 \times 2 \times 2$ (no sym), r²SCAN | 1.287 | 0.883 | 31% |
| Si64, $2 \times 2 \times 1$ mesh, r²SCAN | 18.5 | 13.2 | 29% |

### Dielectric-Model Mixing on Insulator Slabs (`0d12a26`, Leto RTX 4000 Ada)

H-terminated Si(111) $1 \times 1$ slabs with 20 Bohr vacuum ($6 \times 6 \times 1$ k-mesh, 15 Ha; `PLAN.md` §9):

| Slab | Plain Anderson (steps: median s) | Automatic Dielectric Model (steps: median s, $\varepsilon$ chosen) |
| --- | --- | --- |
| H-Si(111), 4 bilayers (gap 0.95 eV) | 18, 17 : 0.91 s | 16, 13 : **0.68 s** ($\varepsilon = 8.0$) |
| H-Si(111), 8 bilayers (gap 0.77 eV) | 43, 33 : 6.03 s | 13, 13 : **1.58 s** ($\varepsilon = 9.5$) |
| H-Si(111), 12 bilayers (gap 0.73 eV) | 26, 33 : 7.99 s | 14, 14 : **3.63 s** ($\varepsilon = 10.0$) |
| H-Si(111), 16 bilayers (gap 0.71 eV) | not converged in 80 steps | 15, 14 : **6.45 s** ($\varepsilon = 10.2$) |

---

## Displaced Si216, Warm Restarts, XL-BOMD & Workflows

### Displaced Si216 Cold r²SCAN (Trillian RTX A4000, `sm_86`)

For a $3 \times 3 \times 3$ displaced Si216 supercell (`15 Ha`, $\Gamma$, 518 bands, mixed precision, symmetry off, `scf_rtol=1e-9`, `scf_etol=1e-11`; `README.md`), passing `mix_kerker_q0=0.65, mix_alpha=0.9, fp32_until=0.003, eig_tol_factor=0.18, mix_fcc_repeats=3` cut cold SCF iterations from `15 → 13` and reduced median total time (setup + SCF + forces + stress) on two independently displaced cells:

- Geometry 1: **`29.59 s → 25.24 s`**
- Geometry 2: **`28.52 s → 25.39 s`**

(Global mixing with the same schedule took 14 steps on both cells; a third displaced geometry took 14 steps with either mixer. On smaller LiF cells the FCC split increased step counts — tune screening to the cell size.)

### Warm Restarts Along Paths (RTX 4000 Ada)

`tools/bench_path.py` with `0.01 Bohr` rms atomic moves per step (move + SCF wall time per geometry):

- At `4693921` (`README.md`, `PLAN.md` §9): Si64 PBE `1.53 s` warm vs `2.5 s` cold; LiF64 PBE `1.27 s` vs `1.7 s` cold; LiF64 r²SCAN `1.58 s` vs `2.1 s` cold.
- After automatic Kerker + tail optimizations (Leto, `PLAN.md` §9): Si64 PBE `0.70 s`, LiF64 PBE `0.91 s`, Si2 $8 \times 8 \times 8$ `0.51 s`, Li54 PBE `0.64 s` per warm geometry.

### Dissipative XL-BOMD NVE Trajectories (RTX 4000 Ada)

Velocity-Verlet NVE with `restart_xl=5, restart_xl_steps=3` (`d7b78e7` / `3670587` vs default converged warm restart, `README.md` & `PLAN.md` §9):

| System & Trajectory | Default Restart (s/step, drift) | XL-BOMD `K=5, N=3` (s/step, drift) | Speedup |
| --- | --- | --- | ---: |
| Si64 $\Gamma$, 12 Ha PBE (1000 × 2 fs, ~375 K) | `0.574 s/step`, `+0.006 meV/atom/ps` | **`0.124 s/step`**, `-0.002 meV/atom/ps` (fluct. `0.035 meV/atom`) | **4.6×** |
| Li54 bcc $\Gamma$, 20 Ha MV-smearing (400 × 1 fs, ~315 K) | `0.682 s/step`, `-0.021 meV/atom/ps` | **`0.279 s/step`**, `+0.041 meV/atom/ps` (fluct. `0.0095 meV/atom`) | **2.4×** |
| $\beta$-cristobalite SiO₂, 24 atoms, 25 Ha PBE (1000 × 1 fs, ~1160 K) | `0.265 s/step`, `-0.080 meV/atom/ps` | **`0.053 s/step`**, `+0.56 meV/atom/ps` (fluct. `0.24 meV/atom`) | **5.0×** |

!!! warning "Opt-in RMM-DIIS (`restart_xl_rmm=2`)"
    RMM-DIIS lowered Si64 to `0.134 s/step` (`+0.067 meV/atom/ps`) prior to `d7b78e7`, but heated hot $\beta$-cristobalite SiO₂ at `+22.8 meV/atom/ps` due to velocity-correlated force errors. It remains off by default (`restart_xl_rmm=0`).

### Derived Workflows, Concurrent Labeling & PAW Regimes (RTX 4000 Ada)

| Workflow | System & Settings | Baseline | LoupDFT Optimized | Gain |
| --- | --- | --- | --- | ---: |
| **Phonon force constants** (`loupdft.phonons`) | LiF8 r²SCAN $\Gamma$ (2 of 48 displacements, `rtol=1e-10`) | 5.94 s (all 48) | **0.75 s** | **7.9×** |
| **Phonon force constants** (`loupdft.phonons`) | Si8 PBE $2 \times 2 \times 2$ (1 of 48 displacements) | 30.5 s (all 48) | **1.48 s** | **20.6×** |
| **Motif folding** (`loupdft.folding`) | Si216 = 27 copies of distorted 8-atom motif (28 Nov ninth-review measurement) | full supercell | folded motif (`loupdft/folding.py`) | **30–58×** |
| **Concurrent GPU labeling** (`loupdft.concurrent.label` + device pool) | 24 small cells (Si2 $4^3$, GaN $2^3$, H₂O $\Gamma$; SCF + forces + stress, Leto) | 8.2 cells/s (1t pre-pool) / 9.2 cells/s (1t pooled) | **16.4 cells/s** (4 threads, pooled) | **~1.8×** (vs 1t pooled) |
| **Concurrent GPU labeling** | 16 medium cells (Si8 $3^3$, LiF8 $2^3$, Leto) | 1.75 cells/s (1t) | **2.55 cells/s** (4 threads, pooled) | **1.46×** |
| **Device & FFT plan pool** | `System()` construction (Si2, GaN, H₂O, Leto) | 8.5–14.9 ms (free `1.2 ms`) | **3.1–6.3 ms** (free `0.01–0.02 ms`) | **2.4–3.8×** |

**Reduced PAW production regimes** (`tools/regimes.py --small`, `22d7410` / `a038d72`, Leeloo / Murphy RTX 4000 Ada, `PLAN.md` §9):

| Regime (Reduced Size) | Atoms / Bands | SCF Result | Forces + Stress | Arena Estimate / High Water |
| --- | --- | --- | ---: | ---: |
| R1: NiO AFM-I, r²SCAN PAW, $4^3$ k (18 irr.) | 16 / 135 | 16 steps, 65 s | 1.3 s | 17.6 / 9.5 GB |
| R2: Pt(111) $2 \times 2 \times 5$ + 15 Å vac, PBE PAW + D3 | 20 / 4 k | 31 steps, 38 s | D3 0.16 s (CPU) | 6.6 / 4.4 GB |
| R3A: LiCoO₂ $2^3$ − 1 Li, PBE PAW, $\Gamma$ | 95 / 537 | 49 steps, 44 s | 0.4 s | 6.8 / 3.0 GB |
| R3B: LiCoO₂ $2^3$ − 1 Li, r²SCAN PAW, $\Gamma$ | 95 / 537 | 53 steps, 80 s | 0.8 s | 8.4 / 4.0 GB |
| R3A: LiCoO₂ $4 \times 2 \times 2$ − 1 Li, PBE PAW, $\Gamma$ | 191 / 1074 | 54 steps, 228 s | 1.0 s | 24.7 / 9.6 GB |

---

## TenXC v11 & v10: shielding benchmark { #tenxc-v10-basis-comparison }

[**TenXC v11**](tenxc.md#two-level-decomposition) (`xc="tenxc-v11", device="native"`) combines the SignedMid energy model with a two-level basis, GPU H-lean grid and FP32 3-center/GIAO/correlated stack, running **2.72× faster** than default `v10/pcSseg-2` and **1.04× faster** than default `PBE0/pcSseg-2` on RTX 4000 Ada while lowering S13 from `0.6056%` to `0.4758%`. For uniform-basis calculations, `v10/pcSseg-2` with `fast=True` runs near default PBE0 wall time, while strict uniform `v10/pcSseg-3` remains best for absolute O–H and N–H proton shieldings when resources permit. No preset was best for every observable.

### Full NS372 panel: 117 molecules, 372 sites

| Method | Basis / Mode | ¹H MAE (124 sites, ppm) | Non-H MAE (248 sites, ppm) | All-site MAE (372 sites, ppm) | S13 (372 sites, %) | Summed time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Native PBE0 | `pcSseg-2` (default) | 0.150 | 25.286 | 16.907 | 3.0664 | 29.39 |
| Native PBE0 | `pcSseg-2` (`grid=1, tol=1e-6`) | 0.150 | 25.285 | 16.907 | 3.0665 | 23.69 |
| Native PBE0 | `pcSseg-3` | 0.195 | 25.772 | 17.247 | 3.2274 | 71.44* |
| TenXC v10 | `pcSseg-2` (default) | 0.135 | 3.196 | 2.175 | 0.6056 | 76.99 |
| **TenXC v10** | **`pcSseg-2` (`fast=True`)** | **0.135** | **3.189** | **2.171** | **0.6066** | **31.05** |
| **TenXC v11** | **Two-level + GPU H-lean grid** | **0.067** | **3.227** | **2.174** | **0.4758** | **28.27** |
| TenXC v10 | `pcSseg-3` | 0.049 | 3.405 | 2.286 | 0.4955 | 201.73† |

**Timing.** Unmarked rows were measured in a single same-process mirrored run (averaging forward and reverse orders after warm-up, default production environment) on one exclusive **RTX 4000 Ada**. Relative to default PBE0/`pcSseg-2` (`29.39 s`), `v11` is **0.96×** (**1.04× faster**, faster on `90/117` molecules) and `v10 fast=True` is **1.06× slower**; relative to matched-settings PBE0 (`23.69 s`), `v11` is **1.19× slower** (faster on `47/117` molecules, including `5.48 s` vs `6.11 s` on the 36 H-free molecules) and `v10 fast=True` is **1.31× slower**. Relative to default `v10/pcSseg-2` (`76.99 s`), `v11` is **2.72× faster** (`117/117` molecules).

\* Separate exclusive **RTX A4000** run (`71.438 s`). **Do not compute speed ratios across the two GPUs.**  
† Separate exclusive **RTX 4000 Ada** run (`201.730 s`; `v10/pcSseg-2` took `77.968 s` on that build).

All rows use the same GIAO-CCSD(T)/`pcSseg-3` reference, so `pcSseg-2` and `v11` errors include basis mismatch. S13 averages 100 times each site's absolute error divided by its isotope's fixed retained reference range. Unlike mean absolute error (MAE) in ppm, it gives more weight per ppm to narrow-range isotopes. On the **97 non-development molecules** (314 sites), S13 is **0.4641%** for `v11` vs **0.6000%** for `v10/pcSseg-2`, **0.6014%** for `v10/pcSseg-2 (fast=True)` and **0.4738%** for `v10/pcSseg-3`.

**Within-molecule ¹H spacings & environment split.** Across 62 pairs in 29 molecules, contrast MAEs were **0.0953 / 0.0950 ppm** for PBE0 (`pcSseg-2` / `pcSseg-3`), **0.0807 / 0.0813 / 0.0387 ppm** for TenXC v10 (`pcSseg-2` / `pcSseg-2 fast` / `pcSseg-3`), and **0.0517 ppm** for **TenXC v11**. Part of v11's ¹H gain comes from bias cancellation on C–H bonds (70 sites: `0.0508 ppm` MAE, `+0.021 ppm` bias, `0.058 ppm` SD); on other H (54 sites, O–H / N–H / etc.) uniform `v10/pcSseg-3` (`0.0531 ppm`) remains better than `v11` (`0.0885 ppm`). Individual heavy sites can worsen on `v11` relative to `v10/pcSseg-2` (largest regressions: `CH₃COCH₃/¹⁷O` `+4.80 → +9.73 ppm`, `CH₃CHO/¹⁷O` `+3.36 → +7.07 ppm`, `H₂S/³³S` `-0.64 → +3.69 ppm`).

**Settings.** All rows used `def2-universal-jkfit`, centroid GIAO and no fitted offsets. Strict rows used grid level 3, SCF `1e-10`/`1e-7`, `nomega=16`, `tol=1e-9`; `v10 (fast=True)` and `v11` used [fast numerics](tenxc.md#convergence-and-limits) (`v10 fast` max shift vs strict `v10`: `0.006 ppm` ¹H, `0.365 ppm` heavy on `PN/³¹P`; on the 20 development molecules, `v11` agrees with tight FP64 two-level `v10` to `|ΔS13| = 0.0038 pp`, max `0.007 ppm` ¹H and `0.385 ppm` heavy on `P₄/³¹P`).

### Mixed basis: eight-molecule diagnostic { #mixed-basis-diagnostic }

This exploratory **TenXC v10 only** comparison covers 9 ¹H and 14 non-H sites in eight reused development molecules, not the full 117-molecule panel.

| Orbital basis | ¹H MAE (ppm) | Non-H MAE (ppm) | Summed time (s) |
| --- | ---: | ---: | ---: |
| Uniform `pcSseg-2` | 0.10969 | 3.471 | 2.969 |
| `pcSseg-3` on H, `pcSseg-2` elsewhere | 0.05422 | 3.637 | 4.076 |
| Uniform `pcSseg-3` | 0.03650 | 3.170 | 6.595 |

The [explicit mixed list](guide/nmr.md#mixed-basis-for-protons) improved eight of nine proton sites over uniform `pcSseg-2`, but **increased non-H MAE**. Sulfur in H₂S worsened and phosphorus in HCP still had a large error. The list changes the coupled response, not just the entries for hydrogen.

Times are sums of per-molecule estimates on **one RTX 4000 Ada**, averaging both mirrored orders after warm-up. They include fresh PySCF `gto.M` construction with an element-to-basis mapping, SCF and native NMR through the returned tensor. They do **not** time `shielding`'s high-level basis loader or predict throughput for the full panel.

### Protocol and attribution { #ns372-protocol }

- Source: Schattenberg & Kaupp, [NS372 paper](https://doi.org/10.1021/acs.jctc.1c00919) and [supporting workbook](https://doi.org/10.1021/acs.jctc.1c00919.s002), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The tables are derived aggregate errors, not reproduced reference data. Use the original S23 geometries, S2 absolute GIAO-CCSD(T)/`pcSseg-3` shieldings and S13 inclusion rules. Average trace/3 over equivalent atoms first; each retained assignment counts once.
- Calculations: gas-phase native PBE0 and [TenXC v11 / v10 (SignedMid)](tenxc.md#energy-model) with the settings above. The panel includes 20 development molecules; it is **not blind validation**. Neither the absolute shielding errors nor the ¹H contrasts measure agreement with experimental chemical shifts.
- The [water example](tenxc.md#run-a-calculation) uses independent illustrative coordinates. [Numerical verification](verification.md#tenxc-v10-verification) checks the solver, not agreement with a reference chemistry method.

---

## Crystal GIPAW, Molecular GIAO NMR & Solvation / QM-MACE

### Crystal GIPAW NMR vs. QE-GIPAW (Murphy, 10 Dec 2026)

Same-host comparison on Murphy (1× RTX 4000 Ada vs. 18-core Xeon w5-2565X with MKL, 18 MPI ranks, best of 1/2 pools; α-quartz shifted $3 \times 3 \times 3$ k-mesh, `PLAN.md` §12):

| Quartz Case (Commit) | QE-GIPAW Best (`pw.x` + `gipaw.x`) | LoupDFT Wedge (SCF + NMR, full process) | NMR Speedup | End-to-End Speedup |
| --- | --- | --- | ---: | ---: |
| Norm-conserving, 50 Ry (`a5ae3f8`) | `0.89 + 11.25 s` (2 pools) | `1.06 + 4.05 s` (`5.63 s` proc) | **2.8×** | **2.2×** |
| Ultrasoft, 40/400 Ry (`b73f286`) | `1.15 + 10.20 s` (2 pools) | `1.46 + 4.60 s` (`6.7–7.1 s` proc) | **2.2×** | **1.6×** |
| PAW, 40/240 Ry PBE (`b73f286`) | `1.98 + 10.93 s` (QE 7.6 build) | `1.72 + 5.37 s` (`7.7 s` proc) | **2.0×** | **1.7×** |

### Single-GPU Molecular GIAO NMR, COSX, LDF, Gradients & Solvation (`PLAN.md` §§14, 15.36–15.41, 16)

**Historical single-GPU `shielding()` baseline (PBE0 / `pcSseg-2`, `def2-universal-jkfit`, grid level 3):**

| Molecule (Atoms, $N_{\text{AO}}$) | GPU & Commit | LoupDFT Native Wall (s) | Breakdown / Comparison |
| --- | --- | ---: | --- |
| Alanine (13, 314) | Murphy RTX 4000 Ada (`fdcfa09`) | **2.80** | GPU4PySCF 1.9.3: `8.79 s`; exact CPU PySCF (18t): `25 + 37 = 62 s` |
| Caffeine (24, 644) | Murphy RTX 4000 Ada (`fdcfa09`) | **17.3** | DF build `2.3`, SCF `6.9`, GIAO J/K `4.1`, CPHF `1.7`, GIAO XC `0.56`; GPU4PySCF OOM |
| Ala₄ (43, 1064) | Murphy RTX 4000 Ada (`fdcfa09`) | **~60** | DF build `8.8`, SCF `22.6`, GIAO J/K `15.8` |
| Caffeine (24, 644) | Coraline RTX A4000 (`885ecd9`) | **10.88** (auto) | `work_host`: `11.28 s` (+3.7%); `direct`: `108.87 s` (10.0×, `<= 1e-4 ppm`) |
| Ala₄ (43, 1064) | Coraline RTX A4000 (`885ecd9`) | **43.10** (auto) | `hwsplit` (7.55 GiB arena): `52.06 s` (+20.8%); `direct`: `450.36 s` (10.3×, `<= 3e-4 ppm`) |

**Slow-FP64 workstation stage accelerations (RTX 4000 Ada, `PLAN.md` §§15.36, 15.38–15.39, 15.41, isolated stage medians, not whole shielding times):**

- **Compact 224-product warp kernel + primitive sharing (`195d39e`, `9c62ab6`, `4db8b4e`):** Ordinary 3-center integrals fell `1,147 → 851 ms` (`Ala4/pcSseg-2`) and `1,317 → 1,040.5 ms` (`Ala8/pcSseg-1`); magnetic 3-center integrals fell `1,632 → 1,340 ms` and `1,990 → 1,718 ms`. (Retained strictly for slow-FP64 GPUs with FP32/FP64 ratio $\ge 16$; disabled on A100 where it regressed.)
- **Grouped Becke point-lane partition (`a53664d`):** Fine-grid partition fell `152 → 79 ms` on `Ala4` (511,216 points) and `845 → 583 ms` on `Ala8` (988,728 points), exact weight parity.

**Seminumerical exchange (`COSX`) & Local DF (`LDF`) scaling (`PLAN.md` §14):**

- **COSX on 83-atom `ala8`** (`nao=2064`, `naux=3865`, `nocc=157`, Murphy `sm_89`, `9052ecf`, split $B = 61.37$ GiB, historical opt-in SCF timing): Dense DF `k_time = 94.84 s`, SCF `125.87 s`, wall `206.82 s` vs. COSX L0 `k_time = 19.60 s` (**4.84×** faster $K$), SCF `94.74 s` (`−24.7%`), wall `175.34 s` (`ΔE/atom = +2.3e-5 Eh`). Measured $K$ scaling: $O(N^{1.67})$ (COSX) vs. $O(N^{3.28})$ (dense DF).
- **LDF stored fit memory (`5c79ee4`):** `caffeine` `2,064 → 715 MB` (**2.89×**), `ala4` `9,015 → 1,482 MB` (**6.08×**), `ala8` `65,893 → 4,562 MB` (**14.44×** smaller; build `13.41 s` vs `76.86 s` dense). At 24–43 atoms, direct 3c-$J$ still dominates LDF SCF wall time (`caffeine` `34.1 s` vs `14.6 s` dense on Leeloo).

**Analytic nuclear gradients & geometry optimization (`PLAN.md` §16, PBE0 / `pcSseg-2`):**

- **Small-L `coulomb_3c_ip` kernel (Coraline RTX A4000 `sm_86`, 2 reps, parity `<= 9.7e-13 Eh/Bohr`):**
  - Caffeine (`nao=644`): `int3c_ip` `3.47–3.49 → 2.18–2.19 s` (**1.59×**), total gradient `6.70–6.68 → 5.41–5.37 s`.
  - Ala₄ (`nao=1064`): `int3c_ip` `11.19–11.28 → 6.68–6.70 s` (**1.68×**), total gradient `22.73–22.92 → 18.24–18.23 s`.
- **Alanine BFGS optimization (`fmax = 0.001 eV/Å`, Leeloo shared RTX 4000 Ada):** Native GPU completed 78 steps in **`412 s`** (warm SCF `4–7` cycles, mean SCF `3.05 s`, gradient `2.15 s`) vs. CPU PySCF 77 steps in `800 s` (aligned RMSD `1.7e-4 Å`).

**Solvation & QM/MACE Snapshot NMR (`459c983`, `206c671`):**

- **Mode A explicit-droplet snapshot NMR (`206c671`, RTX A4000 `sm_86`):** End-to-end showcase in `benchmarks/solvation_nmr/run_benchmark.py` with $O(N)$ `ddCOSMO` outer continuum ran at **`7.77 s/snapshot`**.
- **BLAS CGS2 GMRES (`459c983`):** Replacing per-dot-product MGS2 loops with 2-pass `dgemv` CGS2 and single-GEMV basis updates in `GtoPcm::solve_gmres` and `GtoDdCosmo::solve_B_gmres` cut host-device synchronizations by `~15×`.

---

## TenXC v7.1 & v6 Scaling, GIAO NMR & Periodic GPU Benchmarks

### Mirrored `ABBA` Molecular `TenXC v7.1` vs. `v7.0` / `v7_base` / `TenXC v6` (RTX 4000 Ada, 20 GiB)

Measured on completely idle `leeloo` (**1× NVIDIA RTX 4000 Ada, `sm_89`, 20 GiB VRAM**, `OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8`) in fresh isolated child processes with 50 ms NVML peak VRAM polling (`LOUPDFT_TENXC_THC=auto`, exact FP64 RI reference verified on `H2O`..`coronene`). Compares `v7_base` (`1c966f0`), `TenXC v6` (Wave-2 `tenxc-v6-on4` `2197f42` with OV-BOMP THC & zero-spill DF), `TenXC v7.0` (`fd01b09`), and **`TenXC v7.1`** (`380717b`: flagship `v7_1` `sc_a35_x40` + zero-$\sigma^2$ `v7_1_tm` `MR-OS-Ring` + 1-pass host-spilled compressed DF build in `gto_df.cu`):

| Case (Basis, $N_{\text{AO}}$, Atoms) | `v7_base` (`1c966f0`) | `TenXC v6` (Wave-2) | `TenXC v7.0` (`fd01b09`) | **`TenXC v7.1` (`v7_1` / `v7_1_tm`)** | Speedup / VRAM & Energy Parity |
| --- | ---: | ---: | ---: | ---: | --- |
| `H2O` (`def2-tzvp`, 43, 3) | 0.71 s | 0.80 s (`1,986 MiB`) | **0.63 s** (`924 MiB`) | **0.63 s** (`924 MiB`) | **1.27×** vs `v6`, **2.15×** less VRAM (`+4.9e-9 Ha`) |
| `C6H6` (`def2-tzvp`, 222, 12) | 3.35 s | — (`4,148 MiB`) | **1.53 s** (`2,442 MiB`) | **1.53 s** (`2,442 MiB`) | **2.19×** vs `v7_base`, **1.70×** less VRAM (`+2.6e-7 Ha`) |
| `C16H34` (`def2-svp`, 394, 50) | 28.04 s | — (`11,480 MiB`) | **7.00 s** (`6,848 MiB`) | **7.00 s** (`6,848 MiB`) | **4.01×** vs `v7_base`, **1.68×** less VRAM (`+2.1e-8 Ha`) |
| `Caffeine` (`def2-tzvp`, 494, 24) | 20.38 s | — (`12,066 MiB`) | **7.74 s** (`7,634 MiB`) | **7.74 s** (`7,634 MiB`) | **2.63×** vs `v7_base`, **1.58×** less VRAM (`+1.8e-6 Ha`) |
| `C24H50` (`def2-svp`, 586, 74) | 76.19 s (`15,646 MiB`) | 15.13 s (`18,010 MiB`) | **16.45 s** (`14,386 MiB`) | **16.45 s** (`14,386 MiB`, RI) | **4.63×** vs `v7_base`, **3.6 GiB** less VRAM vs `v6` (`-9.5e-8 Ha`) |
| `Coronene` (`def2-tzvp`, 816, 36) | 78.36 s (`17,564 MiB`) | 32.91 s (`17,972 MiB`) | **34.61 s** (`17,578 MiB`) | **34.61 s** (`17,578 MiB`, RI) | **2.26×** vs `v7_base`; **1.80×** faster corr vs `v6` (`-2.3e-7 Ha`) |
| **`C36H74`** (`def2-svp`, 874, 110) | 201.33 s (`19,764 MiB`) | 54.49 s (`17,992 MiB`, THC) | 42.83 s (`17,684 MiB`) | **`42.98 s`** (`17,328 MiB`) / **`40.95 s`** (`v7_1_tm`, RI) | **4.7×** vs `v7_base`, **1.27×–1.33× faster than `v6`**, `664 MiB` less VRAM |
| **`C48H98`** (`def2-svp`, 1162, 146) | **OOM** (`20 GiB`) | 142.39 s (`18,010 MiB`, THC) | 460.94 s (`bld=333.8 s`) | **`171.56 s`** (`bld=43.7 s`) / **`163.83 s`** (`v7_1_tm`, THC) | **7.6×** faster build (`fit_x` `>26×`), **2.69×–2.81×** vs `v7.0`, `0` OOM |
| **`C6H6` GIAO NMR** (`pcSseg-2`, 300) | — | 103.83 s (`6,890 MiB`) | **99.93 s** (`6,786 MiB`) | **99.93 s** (`6,786 MiB`) | **1.04×** faster & lower VRAM than `v6` |
| **`Caffeine` GIAO NMR** (`pcSseg-1`, 288) | — | `> 600 s` *(timeout; `828 s`)* | **353.16 s** (`15,242 MiB`) | **353.16 s** (`15,242 MiB`) | **2.34× faster than `TenXC v6`** |
| `Alanine` Correlated Grad (`def2-svp`, 119) | — | — (`3,224 MiB`) | **11.84 s** (`2,088 MiB`) | **11.84 s** (`2,088 MiB`) | **1.54×** lower VRAM vs `v6` |

### `TenXC v7.1` GPU 3d-TM NMR & Periodic Plane-Wave Speedups (`380717b`)

- **GPU 3d-TM `MR-OS-Ring` GIAO NMR (`pcSseg-2`, `coraline` RTX A4000 `sm_86`, 16 GiB):**
    - `Ni(CO)4` (`nao=361`): **`56.6 s`** (`scf=7.5 s`, `nmr=49.1 s`) vs. `831.2 s` CPU prototype (**`14.7×` speedup**), $^{61}\mathrm{Ni} = -1{,}402.4\ \mathrm{ppm}$.
    - `Fe(CO)5` (`nao=433`): **`89.4 s`** (`scf=9.4 s`, `nmr=80.1 s`) vs. `1,723.3 s` CPU prototype (**`19.3×` speedup**), $^{57}\mathrm{Fe} = -2{,}318.8\ \mathrm{ppm}$.
- **Native GPU Periodic `System.tenxc_v7()` (`SEX-1shot` + Bloch-ISDF `Full-PGG`, zero DDH loop):**
    - `Si` (`4×4×4`): **`73.4 s`** (`a_sr=0.25`, full-PW `K_SR`) / **`32.2 s`** (`a_sr=0.00`) on RTX A4000 (`sm_86`) vs. `228 s` CPU prototype (**`3.1×–7.1×` speedup**).
    - `Ice VIII`: **`26.4 s`** on RTX 4000 Ada (`sm_89`) vs. `126.3 s` CPU prototype (**`4.8×` speedup**).
- **Wave-2 `TenXC v6` (`tenxc-v6-on4` `2197f42`, merged into `main`):** OV-BOMP AO-LS-THC (`4.5×–8.7×` molecular correlation), periodic Bloch-ISDF + 3D $k$-FFT (`21×–81×`), and single-pass fused G-space `dRPA + xring` + zero-FFT `LrBandExchange` (`8.7×–17.8×`).

---

## Molecular TenXC v4, Correlated NMR & Phase 2 Timings

### Molecular `TenXC.v4` 3d-TM & Open-Shell UKS Speedups (`b989cc2`, `837fbbe`, `1948a2f`, `9ec48e5`)

ABBA-verified molecular `TenXC.v4` speedups on **RTX 4000 Ada (`sm_89`)** with exact FP64 energy parity:

| Commit & Optimization | System (Basis) | Measured Speedup / Wall Time | Energy Parity |
| --- | --- | --- | --- |
| **`b989cc2`:** Fused mode-8 RI-dRPA + canonical $\kappa$-MP2, FP32 UKS XC/SCF + shifted-DIIS handoff, tangent stability | `Fe(CO)5` | **2.16×** total / **2.68×** SCF | `dEscf = 2.8e-9 Ha` |
| **`b989cc2`:** Same | `Mn(CO)5` (UKS) | **3.44×** total / **3.92×** SCF | `dEscf = 8.8e-11 Ha` |
| **`b989cc2`:** Same | `UracilDimer` | **1.01×–1.06×** total | `dEscf < 7e-10 Ha` |
| **`b989cc2`:** Occupied-virtual tangent + FP32 linear $K$ in `check_stability` | Stability Davidson response | **6× faster** (exact FP64 preserved for Newton steps) | exact |
| **`1948a2f`:** Coarse-grid + FP32 `gpu_response` | Stability & Newton response | **~10× faster** response evaluations | `1e-8` SCF / `1e-6` post-SCF |
| **`837fbbe`:** Dual-spin stacked mGGA XC GEMMs (Ozaki slices 8 → 2/chunk) + incremental UKS XC/K (`murphy`, ABBA vs `288369c`) | `cucl4_d2d` (`def2-TZVP`, UKS) | SCF `6.99 → 5.30 s` (**1.32×**), total `7.62 → 5.94 s` (**1.28×**) | `dEscf = 1.8e-12 Ha` |
| **`837fbbe`:** Same | `fe_h2o6_hs` (`def2-TZVP`, UKS) | SCF `23.57 → 19.11 s` (**1.23×**), total `25.19 → 20.72 s` (**1.22×**) | `dEscf = 5.0e-12 Ha` |
| **`837fbbe`:** Same | `benzene_dimer` (`def2-TZVP`) | SCF `3.35 → 3.33 s` (`1.01×`), total `7.21 → 7.18 s` | `dEscf = 1.1e-12 Ha` |
| **`837fbbe`:** Isolated `GtoGrid::vxc_uks` kernel | `uks_f64` / `uks_m3` | `567.8 → 401.6 ms` (**1.41×**); incremental `uks_m3`: `78.7 ms` | `0.00e+00 Ha` / `max\|dV\| <= 1.6e-10` |

- **Newton-SCF memory fix (`9ec48e5`):** Eliminated bump-arena-leaking `fit_j.set_grid` toggles inside RKS/UKS `gpu_response`, reused attached `(mo_coeff, mo_occ)`, and added chunked $K$-factor (`<= 128 MiB`) and `_can_use_k_right` (`<= 256 MiB`) guards — resolving GPU arena OOM on `Fe(CO)5/pcSseg-2` (`nao=433`, `grid_level=4`, `single_switch=None`) during CIAH/Newton SCF.
- **Native CUDA correlated GIAO-TenXC NMR (`f0ab5a2`, `1ecdb91`, `f85d71e`):** `src/operators/gto_rpa_nmr.{hpp,cu}` eliminates 11 of 28 $P \times P \times OV$ GEMMs per frequency in RI-dRPA response and halves in-core covariant Fock / $g_1$ GEMMs via $(k,a) \leftrightarrow (j,b)$ symmetry in SCS-RI-MP2 (with scoped cuBLAS 53-bit FP64 emulation on slow-FP64 CUDA 13+ GPUs; inherited automatically by $\kappa > 0$ regularized SR-MP2), paired with single-pass `giao_k_mat`, AO-contracted `gamma_lagrangian_nmr`, and fused `fxc_apply` / `fxc_giao`. On the matched-basis `pcSseg-2` benchmark vs GIAO-CCSD(T) (17 heavy nuclei across 12 molecules, `1ecdb91`), `TenXC.v4-FULL` achieved **MAE 4.67 ppm / RMSE 6.20 ppm** vs GIAO-CCSD `5.07 / 8.29 ppm`, GIAO-MP2 `15.78 / 26.60 ppm`, and PBE0 `38.33 / 51.55 ppm`.

### Phase 2 Numerical Controls on Alanine (`plans/tenxc-v3.md` §3)

Alanine (`def2-TZVP` / `def2-universal-jkfit`, 228 AOs, Murphy RTX 4000 Ada, 4 CPU threads, `LOUPDFT_OZAKI=0`, warmed ABBA/BAAB means for A/B, single diagnostics for C/D):

| Control Bundle | $N_{\text{aux}}^{\text{lr}}$ | Cycles | SCF (s) | dRPA+OS (s) | Wall (s) | Sampled Peak (MiB) | $\Delta E$ vs A (µEh) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A**: FP64, no `lr_prune`, fine grid only | 582 | 11 | 3.667 | 0.297 | 4.626 | 5,341 | `0` |
| **C**: A + `lr_prune=1e-6` | 429 | 11 | 3.581 | 0.201 | 4.431 | 5,113 | `+0.646` |
| **D**: C + `rpa_f32=True` | 429 | 11 | 3.583 | 0.034 | 4.268 | 5,199 | `+0.658` |
| **B**: D + `coarse_grid_level=0`, `single_switch=0.01` | 429 | 17 | 1.439 | 0.034 | **2.125** | 5,199 | `+0.740` |

**Kernel & fit improvements on Murphy (warmed ABBA/BAAB, `plans/tenxc-v3.md` §§1.3–1.4):**

- **Signed $\tau$ potential projection (Ozaki off):** Alanine `2.125 → 1.899 s` (**−10.62%**, $|\Delta E| = 5.70 \times 10^{-11}$ Eh); ethanol (129 AOs) `0.599 → 0.581 s`.
- **Host Rys reuse + dense shell-pair grouping (`4226dbf` vs `5b3c193`, `TenXC.screened`, `sm_86` binary on Murphy):** Alanine Ozaki on `2.088 → 1.949 s` (cold `2.420 → 2.274 s`, peak `5,577 MiB`, bitwise identical), Ozaki off `2.208 → 2.063 s`; ethanol `0.866 → 0.782 s`.

### Historical Ozaki INT8→FP64 vs. Native FP64 Scaling (`plans/tenxc-v3.md` §7.3)

!!! note "Historical baseline"
    The table below records the earlier `cb627cf`-era TenXC v3 physical baseline (`N_omega=20` Gauss-Legendre, Leto RTX 4000 Ada `sm_89` with `1.37 GiB` background VRAM held by another user process). It demonstrates Ozaki INT8→FP64 acceleration vs. native FP64 on weak-FP64 GPUs; it is not directly comparable to `TenXC.v4` or Phase 2 / screened models above.

| Molecule (Basis) | Atoms / $N_{\text{AO}}$ / $N_{\text{aux}}$ | GEMM Mode | SCF (s) | RPA Total (s) | Total Wall (s) | Peak VRAM (MiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Alanine (`def2-TZVP`) | 13 / 228 / 582 | **Ozaki INT8→FP64** / Native FP64 | 1.43 / 1.42 | **0.17** / 0.32 | **2.49** / 2.80 | 7,397 |
| Caffeine (`def2-TZVP`) | 24 / 494 / 1,242 | **Ozaki INT8→FP64** / Native FP64 | 6.12 / 8.50 | **1.45** / 5.00 | **11.66** / 17.46 | 15,247 |
| Caffeine (`pcSseg-2`) | 24 / 644 / 1,242 | **Ozaki INT8→FP64** / Native FP64 | 8.14 / 11.66 | **2.02** / 6.72 | **14.58** / 24.43 | 15,997 |
| Ala₄ (`def2-TZVP`) | 43 / 783 / 1,989 | **Ozaki INT8→FP64** / Native FP64 | 20.53 / 34.09 | **5.82** / 31.30 | **37.68** / 78.04 | 19,567 |
| Ala₈ (`def2-TZVP`, host-$B$ stream) | 83 / 1,523 / 3,865 | **Ozaki INT8→FP64** | 137.69 | 133.26 | **365.53** | 15,673 |

---

## TenXC v8 & v7.2 Speed & VRAM Improvements (Molecular + Periodic)

### TenXC v8 Unified Engine (`67c94a8`) vs. `v7.2` (`0ac190d`), `v7.1` (`3cde4a7`), LoupDFT GPU `PBE0`, PySCF CPU, and QE 7.6 CPU

Measured on idle **`leto`/`leeloo` (1× NVIDIA RTX 4000 Ada, `sm_89`, 20 GiB)** and **`trillian` (1× NVIDIA RTX A4000, `sm_86`, 16 GiB)** with 50 ms NVML peak VRAM polling (`auto` exact RI / single-pass fused tiled RI; quiet-CPU mirrored `ABBA` for engine & NMR comparisons; matched 24-core Xeon `w7-2595X` MKL+MPI baselines on `leto`):

| Workload | GPU / Host | `v7.1` (`3cde4a7`) | `v7.2` (`0ac190d`) | **`TenXC v8` (`67c94a8`)** | Matched `PBE0` Baseline (GPU / 24c CPU) | Speedup / VRAM Delta vs. `v7.1` |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `C36H74 / def2-SVP` (110 at) | RTX 4000 Ada (`sm_89`) | `40.32 s` / `17.58 GiB` | `30.82 s` / `10.35 GiB` | **`25.91 s` / `7.36 GiB`** (`v8`: `27.22 s / 7.15 GiB`) | GPU `11.76 s` · PySCF 24c `174.67 s` | **`1.56×`** / **`-58%` VRAM** (`6.4×` faster than 24c CPU `PBE0`) |
| `C48H98 / def2-SVP` (146 at) | RTX 4000 Ada (`sm_89`) | `171.56 s` / `18.21 GiB` | `80.26 s` / `13.26 GiB` | **`51.55 s` / `8.40 GiB`** (`tile_lr_a`, exact RI) | GPU `30.59 s` · PySCF 24c `431.34 s` | **`3.33×`** / **`-53.9%` VRAM** (`8.4×` faster than 24c CPU `PBE0`) |
| `C60H122 / def2-SVP` (182 at) | RTX 4000 Ada (`sm_89`) | **OOM** | `172.54 s` / `17.15 GiB` | **`99.04 s` / `12.18 GiB`** (`v8`: `106.87 s / 11.45 GiB`) | GPU `56.53 s` | **`1.74×` vs `v7.2`** (`2.80×` post-SCF) / **`-29–33%` VRAM** |
| `C72H146 / def2-SVP` (218 at) | RTX 4000 Ada (`sm_89`) | **OOM** | **OOM** | **`173.3 s` / `15.68 GiB`** (`v8`: `182.7 s / 15.63 GiB`) | — | **OOM → resident exact tiled RI on 20 GiB card** |
| `Caffeine / pcSseg-1` NMR (`ralda=2`) | RTX A4000 (`sm_86`) | `440.0 s` (`ralda=0`) | `530.2 s` / `9.83 GiB` | **`202.6 s` / `7.17 GiB`** (**`159.3 s` `Log-RPA`**) | — | **`2.62×–3.33×` vs `v7.2`** (`corr_resp 4.17×`) / **`-27%` VRAM** |
| `Cr(CO)6 / pcSseg-2` NMR (`ralda=2`) | RTX A4000 / 4000 Ada | — | `607.5 s` (`sm_86`) / `582.7 s` (`sm_89`) | **`295.3 s`** (`sm_86`) / **`226.2 s`** (`sm_89`, `12.54 GiB`) | — | **`2.06×–2.58×` vs `v7.2`**, exact RI (`0` THC blowup) |
| Periodic `Si 4×4×4` (`20 Ha`, IBZ+ISDF) | RTX 4000 Ada / A4000 | `87.93 s` / `3.77 GiB` | `18.33 s` / `1.62 GiB` | **`2.23 s` / `0.89 GiB`** (`sm_86`) · **`1.17 s`** (`sm_89`, total!) | QE 24c `PBE`: `1.14 s` · **`PBE0(nq=4)`: `23.04 s`** | **`39.4×` vs `v7.1`** (`7.8×` vs `v7.2`, **`19.7×` faster than 24c QE `PBE0`**) |
| Periodic `LiCoO2 3×3×3` (`MR-OS-Ring`) | RTX A4000 (`sm_86`) | `228.80 s` / `5.61 GiB` | `41.17 s` / `1.81 GiB` | **`6.37 s` / `1.19 GiB`** (IBZ+ISDF `< 0.02 µHa/at`) | — | **`35.9×` vs `v7.1`** (**`6.05×` vs `v7.2`**) / **`-78.8%` VRAM** |
| Periodic `LiMn2O4 2×2×2` (`nspin=2`) | RTX A4000 (`sm_86`) | `518.63 s` | `138.24 s` | **`25.89 s` / `2.75 GiB`** (IBZ+ISDF) | — | **`20.0×` vs `v7.1`** (**`5.01×` vs `v7.2`**) |

### TenXC v7.2 Speed & VRAM Baseline (`0ac190d` vs. `v7.1` `3cde4a7`)

Mirrored `ABBA`/`ABBABAAB` benchmarks against `3cde4a7` (`TenXC v7.1`) with zero functional-parameter change on flagship `v7_1`/`v7_2` (exact RI / tiled RI, $\Theta$-only THC, 1-direction magnetic NMR streaming, periodic frequency tiling `16 → 4`, and Sylvester determinant-lemma G-space reduction):

| Workload | GPU | `v7.1` (`3cde4a7`) | `v7.2` Measured | Speedup / VRAM Delta | Parity |
| --- | --- | ---: | ---: | ---: | --- |
| `C36H74 / def2-SVP` (`auto`) | RTX 4000 Ada (`sm_89`, 20 GiB) | `40.32 s` / `17.58 GiB` | **`29.52 s` / `10.36 GiB`** (`leeloo`: `28.84 s`) | **`1.37×`** / **`-7.22 GiB`** | `0.11 µHa` (exact RI) |
| `C48H98 / def2-SVP` (`auto`) | RTX 4000 Ada (`sm_89`, 20 GiB) | `166.97 s` / `19.46 GiB` (RSS `38.2 GiB`) | **`77.08 s` / `13.27 GiB`** (`leeloo`: `73.91 s`, RSS `1.92 GiB`) | **`2.17×–2.32×`** / **`-6.19 GiB`** | `0.01 µHa` (exact RI) |
| `C48H98 / def2-SVP` (`auto`) | RTX A4000 (`sm_86`, **16 GiB**) | host spill / THC | **`13.26 GiB`** (resident exact RI) | Fits cleanly on 16 GiB | Exact RI |
| `C52H106` & `C60H122 / SVP` | RTX 4000 Ada (`sm_89`, 20 GiB) | **OOM** | **`96.38 s / 15.59 GiB`** (`ri`), **`175.41 s / 17.16 GiB`** (`ri_tiled`) | OOM → resident exact RI | Exact RI / tiled RI |
| `Caffeine / pcSseg-1` NMR (`ralda_mode=0`) | RTX A4000 (`sm_86`, 16 GiB) | `439.97 s` / `13.10 GiB` | **`199.95 s` / `9.84 GiB`** (`sm_89`: **`154.43 s`**) | **`2.20×`** / **`-3.26 GiB`** | `5.12e-5 ppm` |
| `Benzene / pcSseg-2` NMR (`ralda_mode=0`) | RTX A4000 (`sm_86`, 16 GiB) | `133.07 s` | **`54.75 s` / `5.43 GiB`** | **`2.43×`** | `3.50e-5 ppm` |
| Periodic `Si 4×4×4 a25` (postproc) | RTX A4000 (`sm_86`, 16 GiB) | `87.93 s` / `3,859 MiB` NVML | **`18.33 s` / `1,655 MiB`** NVML | **`4.80×`** / **`-57.1%`** NVML (`-60.7%` arena) | `0.027 µHa/at` |
| Periodic `Ice VIII 2×2×2` (postproc) | RTX A4000 (`sm_86`, 16 GiB) | `33.49 s` / `2,439 MiB` NVML | **`9.97 s` / `1,749 MiB`** NVML | **`3.36×`** / **`-28.3%`** NVML (`-31.0%` arena) | `0.008 µHa/at` |
| Periodic `LiCoO2 3×3×3 ring` (postproc) | RTX A4000 (`sm_86`, 16 GiB) | `228.80 s` / `5,745 MiB` NVML | **`41.17 s` / `1,857 MiB`** NVML | **`5.56×`** / **`-67.7%`** NVML (`-71.0%` arena) | `0.15 µHa/at` |
| Periodic `LiMn2O4 2×2×2 none` (postproc) | RTX A4000 (`sm_86`, 16 GiB) | `518.63 s` | **`138.24 s`** | **`3.75×`** | `0.081 µHa/at` |

---

## Periodic TenXC v5 GPU Speedups

Replacing 3D slab FFT loops across Periodic TenXC v5 (`System.tenxc_v5()`) with exact G-space Parseval batched GEMMs, a GPU-side 3D Miller LUT, and single-call stacked 56-bit INT8 Ozaki complex GEMMs delivered **14.8×–35.1×** cumulative speedups over `cf2b38b` (which itself already delivered **2.5×–3.6×** via `Opt1-3D` pruned FFTs and FP32 dynamic RPA at `< 3e-8 Ha` parity). All rows below are same-process ABBA-verified measurements:

| Optimization Stage (Commit) | GPU | `Si_222` | `LiCoO2_222` | `NiO_AFM2_222` (`nspin=2`) | `TiO2_rut_224` | Parity |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **`LrBandExchange`** exact G-space Q-basis LR exchange (`8ac1fc3` vs `cf2b38b`) | RTX A4000 (`sm_86`) | `1.39×` | `51.3 → 9.77 s` (**5.26×**) | `281.1 → 41.73 s` (**6.74×**) | — | `dEtot <= 3.0e-8 Ha` (`Si` `1.1e-14`) |
| **`LrBandExchange`** (`8ac1fc3` vs `cf2b38b`) | RTX 4000 Ada (`sm_89`) | `1.31×` | `42.2 → 7.84 s` (**5.38×**) | — | — | `dEtot = 1.3e-8 Ha` |
| **+ G-space Parseval EXX velocity** `i[K_LR, r]` (`ab20d89`) | RTX A4000 (`sm_86`) | — | `9.64 → 4.68 s` (`10.97×` cum.) | `41.66 → 18.59 s` (`15.12×` cum.) | `68.68 → 53.24 s` (`4.12×` cum.) | `dHW <= 1.0e-14`, `dEps <= 5.7e-14` |
| **+ G-space Parseval RPA body** `M_tile` (`94ec51a`) | RTX A4000 (`sm_86`) | — | `4.61 → 3.82 s` (`13.4×` cum.) | `18.35 → 14.66 s` (`19.2×` cum.) | `53.24 → 52.25 s` (`4.2×` cum.) | `dEtot <= 9.5e-8 Ha`, `dEps <= 4.8e-14` |
| **+ GPU 3D Miller LUT, `pcut=10.5ω`, stacked Ozaki** (`2856bbd`) | RTX A4000 (`sm_86`) | **0.62 s** (`1.03×` Ozaki) | **3.07 s** (`1.03×`) | **8.19 s** (**34.3×** vs `cf2b38b`) | **14.45 s** (**15.2×** vs `cf2b38b`) | `dGap < 1e-14 eV`, `< 1e-10 Ha` |
| **+ GPU 3D Miller LUT, `pcut=10.5ω`, stacked Ozaki** (`2856bbd`) | RTX 4000 Ada (`sm_89`) | **0.51 s** (`1.03×` Ozaki) | **2.51 s** (`1.02×`) | **6.61 s** (**35.1×** vs `cf2b38b`) | **11.92 s** (**14.8×** vs `cf2b38b`) | `dGap < 1e-14 eV`, `< 1e-10 Ha` |

- **Large supercell arena headroom (`e2ae765`):** Raising `LrBandExchange`'s `gscope` budget from 45% to 65% with dynamic `chunk_g` avoided FFT fallback on 28-atom `Pnma` `LiMnPO4` (`nspin=2`, `nbands=136`, `arena_mb=13312`, RTX 4000 Ada `sm_89`), dropping wall time from **`> 25 min` to `217.2 s`** per `tenxc_v5()` call (**> 4×** faster).

---

## Multi-GPU Strong Scaling on `main` (A100-SXM4)

All multi-GPU measurements below are merged on `main` (`92e0c73`, `PLAN.md` §§15.4–15.45) and were run on **distinct physical NVIDIA A100-SXM4 GPUs** with confirmed NCCL transport (see [Multi-GPU & ROCm/HIP](guide/multi-gpu-and-rocm.md) for methodology, placement boundaries, and setup caveats).

### Multi-GPU Molecular PBE0 GIAO NMR (A100-SXM4-80GB, `PLAN.md` §§15.21–15.45)

Dense PBE0 GIAO NMR (`def2-universal-jkfit`, grids `0 → 3`, SCF `1e-10 Ha` / `1e-7`, CPHF `1e-7`), warm process with **fresh fits, grids, SCF, and final shielding tensors** per solve (excluding cold process/communicator initialization and teardown). Speedups compare against the **faster** of the two single-GPU samples:

| Revision / Milestone | System | 1 GPU (s) | 2 GPUs (s) | 4 GPUs (s) | 2 / 4 GPU Speedup | Stage Highlights |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `42ae69a` baseline (§15.21) | `Ala4 / pcSseg-2` | 7.096 | 4.407 | 2.913 | — | Pre-device-fitting / pre-compact-row baseline |
| `42ae69a` baseline (§15.21) | `Ala8 / pcSseg-1` | 15.301 | 10.302 | 7.772 | — | Same |
| `0ce8093` (§15.37 / `README.md`) | `Ala4 / pcSseg-2` | 3.956 | 2.119 | **1.173** | **1.87× / 3.37×** | FP64 CPHF residual replacement (`<= 1.54e-8`); response `3.70×` |
| `0ce8093` (§15.37 / `README.md`) | `Ala8 / pcSseg-1` | 8.464 | 4.376 | **2.334** | **1.93× / 3.63×** | FP64 CPHF residual replacement (`<= 4.29e-9`); response `3.81×` |
| `07b3e36` (§15.44, late TF32 CPHF) | `Ala4 / pcSseg-2` | 3.731 | 1.988 | **1.122** | **1.87× / 3.32×** | CPHF+nuclei `0.225 → 0.172 s` (**3.89×** scaling) |
| `07b3e36` (§15.44, late TF32 CPHF) | `Ala8 / pcSseg-1` | 7.835 | 4.019 | **2.163** | **1.95× / 3.62×** | CPHF+nuclei `0.665 → 0.524 s` (**3.94×** scaling) |
| `c081173` (§15.45) | `Ala4 / pcSseg-2` | 3.670 | 1.997 | **1.102** (`faca54a`: `1.070`) | — | Cross-rank max `3.01e-11 Ha`, `0.000386 ppm` iso |
| `c081173` (§15.45) | `Ala8 / pcSseg-1` | 7.822 | 4.104 | **2.167** (`faca54a`: `2.114`) | — | Independent FP64 CPHF residual `<= 1.59e-8` |

**Large-basis scaling & sampled VRAM capacity (`c081173`, `PLAN.md` §15.45, A100-SXM4-80GB, single sample per placement; NVML 40 ms sampled peak GiB on a participating card):**

| System | AO / Aux | 1 GPU (s / peak GiB) | 2 GPUs (s / GiB per card) | 4 GPUs (s / GiB per card) | Scaling & Capacity Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `Ala4 / pcSseg-3` | 2238 / 1989 | 19.525 s / `49.42 GiB` | 10.083 s / `41.13 GiB` | **5.316 s / `22.92 GiB`** | **3.67×** (1→4); strict `single_switch=None`: `20.798 / 10.114 / 7.351 s` (`1.19e-11 Ha`, separate allocations) |
| `Ala8 / pcSseg-2` | 2064 / 3865 | *host work planned* (`84.83 GiB` resident) | 15.402 s / `61.13 GiB` | **7.860 s / `36.00 GiB`** | **1.96×** (2→4); 2 vs 4 parity `1.28e-11 Ha`, `0.000322 ppm` iso |
| `Ala8 / pcSseg-3` | 4338 / 3865 | — | — | **Refused before allocation** | `110.25 GiB/rank` planned vs `70.73 GiB` available after reserves |

**Workspace & stored-fit memory savings across 4× A100-SXM4-80GB (`PLAN.md` §§15.23, 15.25, 15.28–15.29):**

- **Reclaimable FP32 exchange + grid orbital caches (`6765b1b`, `a27127e`):** Avoided separate device allocations totaling **`9.08 GiB`** (`8.39 + 0.70 GiB`) on `Ala4/pcSseg-2` and **`12.76 GiB`** (`11.84 + 0.91 GiB`) on `Ala8/pcSseg-1` across four cards (cumulative allocation requests, not peak VRAM).
- **Compact screened DF rows (`714e2b1`, `8ed9776`):** Reduced stored 1-card $B$ + inverse map from `8.40 → 4.82 GiB` (`Ala4/pcSseg-2`) and `11.86 → 5.36 GiB` (`Ala8/pcSseg-1`), and the largest 4-card shard from `2.102 → 1.208 GiB` and `2.967 → 1.341 GiB`.

### Multi-GPU Plane-Wave SCF & Crystal GIPAW NMR (`PLAN.md` §§15.4–15.8, 15.45)

| Case (Hardware & Commit) | Metric | 1 GPU | 2 GPUs | 3 GPUs | 4 GPUs | Best Speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `Si216 Γ` (4× A100-40GB, §15.4, ABBA/BAAB medians on 2/4) | SCF only | 5.132 s | 3.647 s | — | 2.735 s | **1.88×** (4 GPUs) |
| `Si216 Γ` (4× A100-80GB, `af11c76`, §15.45, total / SCF) | Total (SCF) | 5.737 s (5.259 s) | 3.733 s (3.453 s) | — | 3.166 s (2.693 s) | **1.95×** SCF (4 GPUs) |
| `Si64`, 10 irr. k-points (4× A100-40GB, §15.4) | SCF only | 6.470 s | 5.233 s | — | 3.849 s | **1.68×** (4 GPUs) |
| `Si64`, 10 irr. k-points (4× A100-80GB, `af11c76`, §15.45) | Total (SCF) | 7.181 s (6.781 s) | 5.466 s (5.165 s) | — | 4.146 s (3.780 s) | **1.79×** SCF; commit `515 → 347 ms` |
| Quartz 64-k, 25 Ha (4× A100-40GB, §15.4 single runs) | NMR (`total`) | 3.722 s (4.846 s) | 2.164 s (3.637 s) | — | 1.433 s (2.749 s) | **2.60×** NMR (4 GPUs) |
| Quartz 64-k, 25 Ha (4× A100-40GB, `d84c112`, §15.5) | First NMR | 3.572 s | 2.140 s | — | 1.439 s | **2.48×** (4 GPUs) |
| Quartz 9-atom $\Gamma$, 25 Ha (4× A100-40GB, §15.5 → §15.6) | Repeat NMR | 0.339 s | 0.298 s | 0.249 s (`nmr_eig=1`: `44.4 ms`) | 0.254 s (`46.7 ms`) | 3 GPUs optimal for $\Gamma$ |
| Quartz 27-atom $\Gamma$, 20 Ha, 84 bands (§15.5 baseline) | Repeat NMR | 771 ms | 580 ms | 367 ms | 384 ms | **2.10×** (3 GPUs) |
| Quartz 27-atom $\Gamma$ + `nmr_eig=1` (`3dafc02`, §15.6) | Repeat NMR | 345.8 ms | 230.9 ms | 140.4 ms | 131.8 ms | **2.62×** (4 GPUs); `nmr_eig=2`: `145.5 ms` |
| Quartz 27-atom $\Gamma$ + projected CG (`3f7898a`, §15.7) | Repeat NMR | 232.7 ms | 153.0 ms | 95.1 ms | 94.9 ms | **2.45×** (1× RTX 4000 Ada: `924.7 → 724.3 ms`) |
| Quartz 27-atom $\Gamma$ + shifted Sternheimer (`314c55d`, §15.8) | Repeat NMR | — | — | **86.67 ms** | **85.21 ms** | Shifted CG `21.94 → 19.81 ms` (4 GPUs) |

!!! note "Historical pre-optimization 4× A100-80GB snapshot (`PLAN.md` §15.2)"
    An earlier single-shot Modal 4× A100-SXM4-80GB run (11 Dec 2026, cold setup not isolated) recorded `si64_k` SCF `6.830 → 4.997 s` (`1.37×`), `quartz_nmr` `4.462 → 1.639 s` (`2.72×`), and `si216_gamma` SCF `5.141 → 3.017 s` (`1.70×`).

---

## See Also

- [Oracle Verification](verification.md) — accuracy bounds behind all timed configurations
- [Multi-GPU & ROCm/HIP](guide/multi-gpu-and-rocm.md) — rank layout, scaling bottlenecks, and ROCm status
- [TenXC v10](tenxc.md) — molecular shielding example, energy model and convergence
- [TenXC API](reference/api.md#tenxc-functional) — molecular gradients and periodic methods
- [Warm Restarts & XL-BOMD](guide/restarts-and-xlbomd.md) — dynamics settings and NVE drift behavior
