---
hide:
  - navigation
---

<div class="loupdft-hero" markdown>

# LoupDFT

A GPU-native C++20 and CUDA electronic-structure engine that keeps the plane-wave Kohn-Sham self-consistent cycle on one or several GPUs in a node, paired with a native GPU Gaussian-type orbital (GTO) molecular engine (`NativeRKS`/`NativeUKS`), GPU implicit solvation, polarizable embedding and QM/MACE coupling, crystal GIPAW / molecular GIAO / correlated TenXC / Curie pNMR shielding, and the **`TenXC v8`** unified molecular (`TenXCV7.v8`, `TenXCV7.v8_tm`) and periodic (`System.tenxc_v7`, `System.tenxc_v7_tm`) fifth-rung functional.

<div class="loupdft-badges">
  <span class="loupdft-badge">C++20 / CUDA</span>
  <span class="loupdft-badge">ROCm / HIP (compile-verified)</span>
  <span class="loupdft-badge">Python 3.12 &amp; ASE</span>
  <span class="loupdft-badge">MIT License</span>
</div>

<div class="loupdft-actions" markdown>
[Install &amp; Build](install.md){ .md-button .md-button--primary }
[Quickstart](quickstart.md){ .md-button }
[TenXC Functional](tenxc.md){ .md-button }
[Architecture](architecture.md){ .md-button }
</div>

</div>

!!! warning "Research code under active development"
    LoupDFT is built layer by layer with every operator gated against independent oracles ([Oracle Verification](verification.md)), but several features remain outside its verified scope — including external-oracle verification of PAW/ultrasoft meta-GGAs, hardware execution of the AMD ROCm/HIP port (compiles cleanly with 0 undefined/leaked CUDA symbols across fat `gfx90a,gfx942,gfx1100`, hardware parity pending), UKS Tier-2 correlated molecular `TenXCV7` gradients, periodic `TenXC` forces/stress with finite-temperature metallic smearing or iterated `SEX-SCF` (production RKS RI/THC molecular gradients and `nspin=1/2` periodic `SEX-1shot`/`Full-PGG`/`MR-OS-Ring` forces & stress are built and FD-verified), and spin-orbit coupling, non-collinear magnetism, or TDDFT. Read [Limitations & Roadmap](limitations.md) before relying on it for production studies.

## Quick look

=== "Python (`System`)"

    ```python
    import numpy as np
    from loupdft.system import System

    a = 10.2  # Bohr
    cell = 0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0.0]])
    with System(
        cell=cell,
        species=["Si_ONCV_PBE-1.1.upf"],
        atom_species=[0, 0],
        frac=[[0, 0, 0], [0.25, 0.25, 0.25]],
        ecut=15.0,
        kmesh=(4, 4, 4),
        symmetry=True,
        xc="pbe",
    ) as s:
        result = s.scf()                 # Hartree atomic units
        derived = s.forces_and_stress()
    print(result["energy"], derived["forces"], derived["stress"])
    ```

=== "ASE (`LoupDFT`)"

    ```python
    from ase.build import bulk
    from loupdft.calculator import LoupDFT

    atoms = bulk("Si", "diamond", a=5.43)
    atoms.calc = LoupDFT(
        pseudopotentials={"Si": "Si_ONCV_PBE-1.1.upf"},
        ecut=400.0,  # eV
        kpts=(4, 4, 4),
        xc="r2scan",
    )
    print(atoms.get_potential_energy(), atoms.get_stress())
    atoms.calc.close()
    ```

See the [Quickstart](quickstart.md) for runnable examples covering plane-wave SCF, asymmetric slab dipole/2D truncation, ASE, native molecular `NativeRKS`/`NativeUKS` SCF and gradients, implicit solvation & QM/MACE, crystal GIPAW / molecular GIAO / Curie pNMR, molecular `TenXCV7.v8` / `v8_tm` (+ GIAO NMR & analytic RI/THC nuclear gradients), and periodic `System.tenxc_v7()` (+ analytic forces & stress).

## Core capabilities

<div class="grid cards" markdown>

-   **Plane-Wave Periodic DFT**

    ---

    Norm-conserving, ultrasoft, and PAW datasets (UPF v2), generated LDA/PBE/r²SCAN kernels matching Libxc 7, collinear spin polarization, space-group symmetry reduction, asymmetric-slab $z$-dipole correction & 2D Coulomb truncation (with work functions and planar potentials), Dudarev [DFT+U](guide/dft-plus-u.md) (`atomic` and `ortho-atomic`), batched [eigensolvers & mixing](guide/solvers-and-mixing.md), [warm restarts & XL-BOMD](guide/restarts-and-xlbomd.md), and [ASE workflows](guide/workflows-and-ase.md).

    [Plane-Wave Guide](guide/plane-wave.md)

-   **Molecular GTO, Solvation & QM/MACE**

    ---

    GPU-native closed-shell (`NativeRKS`) and open-shell (`NativeUKS`) Gaussian Kohn-Sham SCF for HF, LDA, PBE, PBE0, and `r2SCAN`/`r2SCAN0`/`c-r2SCAN0` with dense DF, local DF (`LDF`), GPU `COSX`, device-resident SCF, analytic nuclear gradients (`nuc_grad`), and ASE optimization — coupled natively on GPU to SwIG C-PCM/IEF-PCM/SMD, $O(N)$ ddCOSMO/ddPCM, variational Thole PE, and bidirectional `MACE-POLAR-1` QM/MACE (`loupdft.qmml`).

    [Molecular GTO](guide/molecular-gto.md) &middot; [Solvation &amp; QM/MACE](guide/solvation-and-qmml.md)

-   **NMR Shielding (GIPAW, GIAO & pNMR)**

    ---

    All-electron chemical shielding tensors in ppm for periodic solids via crystal GIPAW (`System.nmr`, 1–4 GPUs, gated against QE-GIPAW) and molecules via GPU-native GIAO CPHF (`loupdft.molecular_nmr`): closed- and open-shell UKS, hyperfine coupling & Curie pNMR, `r2SCAN`/`c-r2SCAN0` Dobson current kernels, solvated/embedded GIAO, and analytic GPU correlated GIAO-TenXC NMR (including $\kappa$-regularized SR-MP2 and UKS correlated hyperfine/pNMR).

    [NMR Shielding Guide](guide/nmr.md)

-   **TenXC v8 Functional (Unified Molecular & Periodic)**

    ---

    Strictly-$O(N^3)/O(N^4)$ GPU-native fifth-rung functional: molecular **`TenXCV7.v8`** & **`TenXCV7.v8_tm`** (`Iso-PGG` LR-ph-Dyson + zero-$\sigma^2$ `Log-RPA` OS-MR + unitarily-invariant `1A-i` LR-AC-SOSEX, unified tiled-RI/THC engine, exact `ralda_mode=2` GIAO NMR & RI/THC analytic nuclear gradients) and periodic **`System.tenxc_v7()` / `tenxc_v7_tm()`** (`a_sr=0.0` `SEX-1shot`/Pulay `SEX-SCF` + Level-1/Level-2 IBZ+ISDF `5×–8×` acceleration + production `nspin=1/2` analytic forces & stress).

    [TenXC v8 Deep Dive](tenxc.md)

-   **Multi-GPU & ROCm / HIP**

    ---

    Single-node multi-GPU execution for plane-wave SCF (`k`-split / band-split), crystal GIPAW NMR, distributed molecular DF SCF and GPU-CPHF GIAO NMR (with device-resident SCF, TF32 predictors + FP64 replacement, and idle NCCL/RCCL reuse), and explicit TenXC `response_gpus` partitioning — plus a compile-verified AMD ROCm/HIP build (`tools/build_hip.sh`) and MI210 verification packager (`tools/package_rocm_nmr.sh`; hardware parity pending).

    [Multi-GPU &amp; ROCm Guide](guide/multi-gpu-and-rocm.md)

-   **Verification & Benchmarks**

    ---

    Every layer is gated against independent oracles (NumPy `pyref`, Libxc 7, Quantum ESPRESSO 7.5/7.6, QE-GIPAW, PySCF/ORCA, GIAO-CCSD(T), complex/real finite differences, and `compute-sanitizer`) and timed end to end on RTX 4000 Ada and 1–4× A100 SXM4 hardware.

    [Benchmarks](benchmarks.md) &middot; [Verification](verification.md)

</div>

## Measured performance snapshot

### Plane-wave SCF (single RTX 4000 Ada, 20 GB)

Cold-start plane-wave SCF to $10^{-9}\ \mathrm{Ha/atom}$ on one **NVIDIA RTX 4000 Ada (20 GB)** (medians of five starts):

| System | PBE | r²SCAN |
| --- | ---: | ---: |
| Si, 64 atoms, $\Gamma$, 153 bands, 23.6k PWs | 0.78 s | 0.90 s |
| Si, 216 atoms, $\Gamma$, 518 bands, 79.5k PWs | 9.8 s | 10.2 s |
| LiF, 64 atoms, 30 Ha cutoff | 1.18 s | 1.50 s |
| Li, 54 atoms (metal) | 0.72 s | — |
| Si, 8 atoms, $3 \times 3 \times 3$ mesh with symmetry | — | 0.30 s |
| Si, 2 atoms, $8 \times 8 \times 8$ mesh (29 k-points) | — | 0.10 s |

On one **NVIDIA A100 SXM4 (40 GB)** against Quantum ESPRESSO 7.6's GPU build at equal force accuracy, LoupDFT reaches **1.9×–3.5×** faster SCF (**2.2×–4.0×** whole-call speedups including setup, forces, and stress) across Si64, LiF64, Li54, and Si216. On asymmetric slabs (4L $(2\times 2)$ Au(111)+CO, $6\times 6\times 1$ k-mesh, $z$-dipole correction), one RTX 4000 Ada finishes in **37.11 s** vs. **108.34 s** for tuned QE 7.6 on 24 Xeon cores (**2.92×** faster while preserving $C_{3v}$ symmetry; `PLAN.md` §18).

### Multi-GPU molecular GIAO NMR & TenXC highlights

End-to-end dense **PBE0 GIAO NMR** on **1–4× NVIDIA A100 SXM4 (80 GB)** with NCCL (`def2-universal-jkfit`, fresh native DF + grid setup through SCF and all nuclear shielding tensors, `PLAN.md` §15.45):

| Molecular system (`PBE0`) | 1 GPU | 2 GPUs | 4 GPUs | 4-GPU peak VRAM/card |
| --- | ---: | ---: | ---: | ---: |
| `Ala4 / pcSseg-2` (medians) | 3.67 s | 2.00 s | **1.10 s** | — |
| `Ala8 / pcSseg-1` (medians) | 7.82 s | 4.10 s | **2.17 s** | — |
| `Ala4 / pcSseg-3` (2238 AO, 1 sample) | 19.53 s | 10.08 s | **5.32 s** | 22.92 GiB |
| `Ala8 / pcSseg-2` (2064 AO, 3865 aux, 1 sample) | *(host work planned)* | 15.40 s | **7.86 s** | 36.00 GiB |

On **molecular `TenXC v8`**, **`TenXCV7.v8`** cuts Blind-15 GMTKN55 WTMAD-2 to **3.797** (`-14.6%`, `393/393`, `0` exclusions) and `W4-11*` CBS MAE to **4.68 kcal/mol** (`-58.5%`), achieves **4.67 ppm Heavy / 0.126 ppm ¹H** MAE on Main-16 `pcSseg-2` GIAO NMR in **43.5 s** (**168× faster** than `GIAO-CCSD(T)` and beating `GIAO-CCSD` `5.71 ppm`), and hits **4.48 ppm ¹³C / 16.65 ppm ¹⁵N** vs. gas-phase experimental aromatic NMR (`2.4×` better than `PBE0`). On one RTX 4000 Ada (`sm_89`, 20 GiB), `TenXCV7.v8` runs 110-atom `C36H74/def2-SVP` in **27.22 s** (`7.15 GiB`), 146-atom `C48H98/def2-SVP` in **51.55 s** (`8.40 GiB` — **3.33× faster** & `-53.9%` VRAM vs. `v7.1`, and **8.4× faster** than 24-core Xeon CPU `PBE0` at `431.3 s`), keeps 218-atom `C72H146/def2-SVP` resident (**182.7 s / 15.63 GiB**), and runs `Caffeine/pcSseg-1` GIAO NMR in **137.9 s** (`sm_89`; `159.3 s` `sm_86`). On **periodic `TenXC v8`** (`System.tenxc_v7()`), `a_sr=0.0` `SEX-1shot` + Level-1/Level-2 IBZ+ISDF reaches **0.269 eV** Orig-8 band-gap MAE with exact **0.00 eV** metallic safeguards, runs `Si 4×4×4` in **1.17 s** (**19.7× faster** than 24-core QE 7.6 `PBE0`), `LiCoO2 3×3×3` in **6.37 s**, and `LiMn2O4 2×2×2` in **25.89 s**, and passes **12/12** production `nspin=1/2` UKS/ISDF/Ring analytic force & stress FD gates (`< 1.6e-7`). Full tables and timings are collected in [Performance Benchmarks](benchmarks.md) and [TenXC v8](tenxc.md).

## The Loup ecosystem

<div class="loupdft-ecosystem" markdown>

LoupDFT is the ab initio data-generation and electronic-structure layer of the Loup atomistic simulation stack:

1. **LoupDFT** computes conservative energies, analytical forces, stress tensors, crystal GIPAW / molecular GIAO / correlated TenXC / Curie pNMR shieldings, concurrent multi-cell GPU training batches (`loupdft.concurrent.label`), and pure-MIT cross-engine QM/MACE workflows (`loupdft.qmml`).
2. **LoupGYM** trains and fine-tunes equivariant MACE foundation models and distills fast interatomic potentials natively in C++/CUDA from LoupDFT reference datasets.
3. **[LoupMD](https://fzwingel-ubt.github.io/LoupMD/)** runs production NVE/NVT/NPT molecular dynamics, relaxations, Monte Carlo, and external-field `MACE-POLAR-1` inference on GPU.

</div>

## License and source

LoupDFT is released under the **MIT License** (Copyright &copy; 2026 Fabian Zwingel; see [`LICENSE`](https://github.com/FZWINGEL-UBT/LoupDFT/blob/main/LICENSE) in the repository). Source code, test suites, and build scripts live on [GitHub](https://github.com/FZWINGEL-UBT/LoupDFT).
