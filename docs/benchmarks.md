# Performance Benchmarks

Every figure on this page is a **direct wall-time measurement** recorded in `README.md`, `PLAN.md`, and `plans/tenxc-v3.md`. No roofline projections or cross-GPU extrapolations are included. Each table specifies the GPU architecture, software baseline, precision policy, and commit provenance.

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
| FP32 Rayleigh-Ritz solve for real wavefunctions | `70d279a` | 2.98 |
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

## Crystal GIPAW & Molecular GIAO NMR

### Crystal GIPAW NMR vs. QE-GIPAW (Murphy, 10 Dec 2026)

Same-host comparison on Murphy (1× RTX 4000 Ada vs. 18-core Xeon w5-2565X with MKL, 18 MPI ranks, best of 1/2 pools; α-quartz shifted $3 \times 3 \times 3$ k-mesh, `PLAN.md` §12):

| Quartz Case (Commit) | QE-GIPAW Best (`pw.x` + `gipaw.x`) | LoupDFT Wedge (SCF + NMR, full process) | NMR Speedup | End-to-End Speedup |
| --- | --- | --- | ---: | ---: |
| Norm-conserving, 50 Ry (`a5ae3f8`) | `0.89 + 11.25 s` (2 pools) | `1.06 + 4.05 s` (`5.63 s` proc) | **2.8×** | **2.2×** |
| Ultrasoft, 40/400 Ry (`b73f286`) | `1.15 + 10.20 s` (2 pools) | `1.46 + 4.60 s` (`6.7–7.1 s` proc) | **2.2×** | **1.6×** |
| PAW, 40/240 Ry PBE (`b73f286`) | `1.98 + 10.93 s` (QE 7.6 build) | `1.72 + 5.37 s` (`7.7 s` proc) | **2.0×** | **1.7×** |

### Molecular GIAO NMR, COSX, LDF & Analytic Gradients (`PLAN.md` §§14, 16)

**Molecular `shielding()` (PBE0 / `pcSseg-2`, `def2-universal-jkfit`, grid level 3):**

| Molecule (Atoms, $N_{\text{AO}}$) | GPU & Commit | LoupDFT Native Wall (s) | Breakdown / Comparison |
| --- | --- | ---: | --- |
| Alanine (13, 314) | Murphy RTX 4000 Ada (`fdcfa09`) | **2.80** | GPU4PySCF 1.9.3: `8.79 s`; exact CPU PySCF (18t): `25 + 37 = 62 s` |
| Caffeine (24, 644) | Murphy RTX 4000 Ada (`fdcfa09`) | **17.3** | DF build `2.3`, SCF `6.9`, GIAO J/K `4.1`, CPHF `1.7`, GIAO XC `0.56`; GPU4PySCF OOM |
| Ala₄ (43, 1064) | Murphy RTX 4000 Ada (`fdcfa09`) | **~60** | DF build `8.8`, SCF `22.6`, GIAO J/K `15.8` |
| Caffeine (24, 644) | Coraline RTX A4000 (`885ecd9`) | **10.88** (auto) | `work_host`: `11.28 s` (+3.7%); `direct`: `108.87 s` (10.0×, `<= 1e-4 ppm`) |
| Ala₄ (43, 1064) | Coraline RTX A4000 (`885ecd9`) | **43.10** (auto) | `hwsplit` (7.55 GiB arena): `52.06 s` (+20.8%); `direct`: `450.36 s` (10.3×, `<= 3e-4 ppm`) |

**Seminumerical exchange (`COSX`) & Local DF (`LDF`) scaling (`PLAN.md` §14):**

- **COSX on 83-atom `ala8`** (`nao=2064`, `naux=3865`, `nocc=157`, Murphy `sm_89`, `9052ecf`, split $B = 61.37$ GiB, historical opt-in SCF timing): Dense DF `k_time = 94.84 s`, SCF `125.87 s`, wall `206.82 s` vs. COSX L0 `k_time = 19.60 s` (**4.84×** faster $K$), SCF `94.74 s` (`−24.7%`), wall `175.34 s` (`ΔE/atom = +2.3e-5 Eh`). Measured $K$ scaling: $O(N^{1.67})$ (COSX) vs. $O(N^{3.28})$ (dense DF).
- **LDF stored fit memory (`5c79ee4`):** `caffeine` `2,064 → 715 MB` (**2.89×**), `ala4` `9,015 → 1,482 MB` (**6.08×**), `ala8` `65,893 → 4,562 MB` (**14.44×** smaller; build `13.41 s` vs `76.86 s` dense). At 24–43 atoms, direct 3c-$J$ still dominates LDF SCF wall time (`caffeine` `34.1 s` vs `14.6 s` dense on Leeloo).

**Analytic nuclear gradients & geometry optimization (`PLAN.md` §16, PBE0 / `pcSseg-2`):**

- **Small-L `coulomb_3c_ip` kernel (Coraline RTX A4000 `sm_86`, 2 reps, parity `<= 9.7e-13 Eh/Bohr`):**
  - Caffeine (`nao=644`): `int3c_ip` `3.47–3.49 → 2.18–2.19 s` (**1.59×**), total gradient `6.70–6.68 → 5.41–5.37 s`.
  - Ala₄ (`nao=1064`): `int3c_ip` `11.19–11.28 → 6.68–6.70 s` (**1.68×**), total gradient `22.73–22.92 → 18.24–18.23 s`.
- **Alanine BFGS optimization (`fmax = 0.001 eV/Å`, Leeloo shared RTX 4000 Ada):** Native GPU completed 78 steps in **`412 s`** (warm SCF `4–7` cycles, mean SCF `3.05 s`, gradient `2.15 s`) vs. CPU PySCF 77 steps in `800 s` (aligned RMSD `1.7e-4 Å`).

---

## TenXC GPU Timings (`plans/tenxc-v3.md`)

### Phase 2 Numerical Controls on Alanine (`plans/tenxc-v3.md` §3)

Alanine (`def2-TZVP` / `def2-universal-jkfit`, 228 AOs, Murphy RTX 4000 Ada, 4 CPU threads, `LOUPDFT_OZAKI=0`, warmed ABBA/BAAB means for A/B, single diagnostics for C/D):

| Control Bundle | $N_{\text{aux}}^{\text{lr}}$ | Cycles | SCF (s) | dRPA+OS (s) | Wall (s) | Sampled Peak (MiB) | $\Delta E$ vs A (µEh) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A**: FP64, no `lr_prune`, fine grid only | 582 | 11 | 3.667 | 0.297 | 4.626 | 5,341 | `0` |
| **C**: A + `lr_prune=1e-6` | 429 | 11 | 3.581 | 0.201 | 4.431 | 5,113 | `+0.646` |
| **D**: C + `rpa_f32=True` | 429 | 11 | 3.583 | 0.034 | 4.268 | 5,199 | `+0.658` |
| **B**: D + `coarse_grid_level=0`, `single_switch=0.01` | 429 | 17 | 1.439 | 0.034 | **2.125** | 5,199 | `+0.740` |

**Recent kernel & fit improvements on Murphy (warmed ABBA/BAAB, `plans/tenxc-v3.md` §§1.3–1.4):**

- **Signed $\tau$ potential projection (Ozaki off):** Alanine `2.125 → 1.899 s` (**−10.62%**, $|\Delta E| = 5.70 \times 10^{-11}$ Eh); ethanol (129 AOs) `0.599 → 0.581 s`.
- **Host Rys reuse + dense shell-pair grouping (`4226dbf` vs `5b3c193`, `TenXC.screened`, `sm_86` binary on Murphy):** Alanine Ozaki on `2.088 → 1.949 s` (cold `2.420 → 2.274 s`, peak `5,577 MiB`, bitwise identical), Ozaki off `2.208 → 2.063 s`; ethanol `0.866 → 0.782 s`.

### Historical Ozaki INT8→FP64 vs. Native FP64 Scaling (`plans/tenxc-v3.md` §7.3)

!!! note "Historical baseline"
    The table below records the earlier `cb627cf`-era TenXC v3 physical baseline (`N_omega=20` Gauss-Legendre, Leto RTX 4000 Ada `sm_89` with `1.37 GiB` background VRAM held by another user process). It demonstrates Ozaki INT8→FP64 acceleration vs. native FP64 on weak-FP64 GPUs; it is not directly comparable to the Phase 2 / screened models above.

| Molecule (Basis) | Atoms / $N_{\text{AO}}$ / $N_{\text{aux}}$ | GEMM Mode | SCF (s) | RPA Total (s) | Total Wall (s) | Peak VRAM (MiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Alanine (`def2-TZVP`) | 13 / 228 / 582 | **Ozaki INT8→FP64** / Native FP64 | 1.43 / 1.42 | **0.17** / 0.32 | **2.49** / 2.80 | 7,397 |
| Caffeine (`def2-TZVP`) | 24 / 494 / 1,242 | **Ozaki INT8→FP64** / Native FP64 | 6.12 / 8.50 | **1.45** / 5.00 | **11.66** / 17.46 | 15,247 |
| Caffeine (`pcSseg-2`) | 24 / 644 / 1,242 | **Ozaki INT8→FP64** / Native FP64 | 8.14 / 11.66 | **2.02** / 6.72 | **14.58** / 24.43 | 15,997 |
| Ala₄ (`def2-TZVP`) | 43 / 783 / 1,989 | **Ozaki INT8→FP64** / Native FP64 | 20.53 / 34.09 | **5.82** / 31.30 | **37.68** / 78.04 | 19,567 |
| Ala₈ (`def2-TZVP`, host-$B$ stream) | 83 / 1,523 / 3,865 | **Ozaki INT8→FP64** | 137.69 | 133.26 | **365.53** | 15,673 |

---

## Multi-GPU Strong Scaling Summary

Measurements from `main` and from the active development branch `mgpu-scaling-16b` are listed separately below (see [Multi-GPU & ROCm/HIP](guide/multi-gpu-and-rocm.md) for methodology and placement caveats).

### `main` — Historical 4× A100-SXM4-80GB Run (`PLAN.md` §15.2)

Single-shot Modal 4× A100-SXM4-80GB run (11 Dec 2026; backend not logged, cold setup not isolated):

| Case (`tools/mgpu_bench.py`) | Metric | 1 GPU | 2 GPUs | 4 GPUs | 1 → 4 Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| `si64_k` (10 k-points, 10 steps) | SCF (`t_total`) | 6.830 s (7.893 s) | 6.283 s (7.335 s) | 4.997 s (6.273 s) | **1.37×** SCF |
| `quartz_nmr` (64 k-points, 13 steps) | NMR (`t_total`) | 4.462 s (5.663 s) | 2.536 s (3.868 s) | 1.639 s (3.028 s) | **2.72×** NMR |
| `si216_gamma` ($\Gamma$, 11 steps) | SCF (`t_total`) | 5.141 s (5.419 s) | 3.662 s (4.402 s) | 3.017 s (3.624 s) | **1.70×** SCF |

### Active Branch (`mgpu-scaling-16b`) — Verified 4× A100-SXM4-40GB (`PLAN.md` §§15.4–15.5)

!!! info "Active branch results — not yet on `main`"
    Measured on four distinct A100-SXM4-40GB GPUs with confirmed NCCL `2.30.7` (12 Dec 2026).

| Case (Branch `mgpu-scaling-16b`) | Metric | 1 GPU | 2 GPUs | 3 GPUs | 4 GPUs | Best Speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `Si216 Γ` (ABBA/BAAB medians on 2/4 GPUs) | SCF | 5.132 s | 3.647 s | — | 2.735 s | **1.88×** (4 GPUs) |
| `Si64`, 10 irr. k-points (ABBA/BAAB medians) | SCF | 6.470 s | 5.233 s | — | 3.849 s | **1.68×** (4 GPUs) |
| Quartz 64-k, 25 Ha (§15.4 single runs) | NMR (`total`) | 3.722 s (4.846 s) | 2.164 s (3.637 s) | — | 1.433 s (2.749 s) | **2.60×** NMR (4 GPUs) |
| Quartz 64-k, 25 Ha (`d84c112`, §15.5) | First NMR | 3.572 s | 2.140 s | — | 1.439 s | **2.48×** (4 GPUs) |
| Quartz 9-atom $\Gamma$, 25 Ha (median of 2) | NMR | 0.339 s | 0.298 s | 0.249 s | 0.254 s | **1.36×** (3 GPUs) |
| Quartz 27-atom $\Gamma$, 20 Ha, 84 bands | NMR | 0.771 s | 0.580 s | **0.367 s** | 0.384 s | **2.10×** (3 GPUs) |

---

## See Also

- [Oracle Verification](verification.md) — accuracy bounds behind all timed configurations
- [Multi-GPU & ROCm/HIP](guide/multi-gpu-and-rocm.md) — rank layout, scaling bottlenecks, and ROCm status
- [TenXC Functional](tenxc.md) — chemistry panels, ablations, and screened preset analysis
- [Warm Restarts & XL-BOMD](guide/restarts-and-xlbomd.md) — dynamics settings and NVE drift behavior
