---
hide:
  - navigation
---

<div class="loupdft-hero" markdown>

# LoupDFT

A GPU-native C++20 and CUDA electronic-structure engine that keeps the plane-wave Kohn-Sham self-consistent cycle on one or several GPUs in a node, paired with a native GPU Gaussian-type orbital (GTO) molecular engine (`NativeRKS`/`NativeUKS`), GPU implicit solvation, polarizable embedding and QM/MACE coupling, crystal GIPAW / molecular GIAO / correlated TenXC / Curie pNMR shielding, and the **`TenXC v7.1`** unified molecular (`TenXCV7.v7_1`, `TenXCV7.v7_1_tm`) and periodic (`System.tenxc_v7`, `System.tenxc_v7_tm`) fifth-rung functional.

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
    LoupDFT is built layer by layer with every operator gated against independent oracles ([Oracle Verification](verification.md)), but several features remain outside its verified scope — including external-oracle verification of PAW/ultrasoft meta-GGAs, hardware execution of the AMD ROCm/HIP port (compiles cleanly with 0 warnings across `gfx90a,gfx942,gfx1100`, hardware parity pending), molecular AO-LS-THC nuclear gradients and periodic `System.tenxc_*` post-SCF forces/stress (dense-RI molecular `TenXC v6` & `v7.1` analytic nuclear gradients are built; periodic EXX/TenXC is post-SCF energy-only on norm-conserving uniform k-meshes), and spin-orbit coupling, non-collinear magnetism, or TDDFT. Read [Limitations & Roadmap](limitations.md) before relying on it for production studies.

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

See the [Quickstart](quickstart.md) for runnable examples covering plane-wave SCF, asymmetric slab dipole/2D truncation, ASE, native molecular `NativeRKS`/`NativeUKS` SCF and gradients, implicit solvation & QM/MACE, crystal GIPAW / molecular GIAO / Curie pNMR, molecular `TenXCV7.v7_1` / `v7_1_tm` (+ GIAO NMR & analytic nuclear gradients), and periodic `System.tenxc_v7()`.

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

-   **TenXC Functional (`v7.1` Unified Molecular & Periodic)**

    ---

    Strictly-$O(N^3)/O(N^4)$ GPU-native fifth-rung functional: flagship molecular **`TenXCV7.v7_1`** (`Iso-PGG` LR-ph-Dyson + $\sigma^2=4.0$ `OS-MP2_diff`, auto AO-LS-THC, native GIAO NMR & analytic nuclear gradients) and zero-$\sigma^2$ **`TenXCV7.v7_1_tm`** (`MR-OS-Ring` for 3d-TM spin states & metal NMR), periodic **`System.tenxc_v7()` / `tenxc_v7_tm()`** (`SEX-1shot` + Pure LR-only Bloch-ISDF `Full-PGG` + `rSE(∞)` + optional `MR-OS-Ring`), plus `TenXC.v6` / `System.tenxc_v6()` and legacy `TenXC.v4` / `System.tenxc_v5()`.

    [TenXC Deep Dive](tenxc.md)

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

On **molecular `TenXC v7.1`** (`380717b`), flagship **`TenXCV7.v7_1`** reaches **2.64 kcal/mol MAE** on 3d-TM5 (sub-1 kcal **0.96 kcal/mol** on octahedral Fe(II) `TM4`), **0.53 kcal/mol** on homodesmotic ASE (**4.9×** better than `v6`), and **4.57 ppm MAE / 5.78 ppm RMSE** on Main-16 `pcSseg-2` GIAO NMR vs. `GIAO-CCSD(T)` (beating `GIAO-CCSD` `5.71 / 9.70`), while zero-$\sigma^2$ **`TenXCV7.v7_1_tm`** (`MR-OS-Ring`) achieves **1.20 kcal/mol MAE** on non-CO Ni(II) spin states (**5.8×** better than `v6`) and tames `Fe(CO)5` `⁵⁷Fe` NMR in **89.4 s** (`19.3×` vs. CPU) on an RTX A4000. On one RTX 4000 Ada (`sm_89`, 20 GiB, mirrored `ABBA`), `TenXCV7.v7_1` runs 110-atom `C36H74/def2-SVP` in **42.98 s** (`v7_1_tm`: **40.95 s**, **1.27×–1.33× faster** and `664 MiB` lower VRAM than `TenXC v6`), 146-atom `C48H98/def2-SVP` in **171.56 s** (`v7_1_tm`: **163.83 s**, `7.6×` faster build than `v7.0`), and `Caffeine/pcSseg-1` GIAO NMR in **353 s** (**2.34× faster** than `v6`). On **periodic `System.tenxc_v7()`**, zero-DDH-loop `SEX-1shot` + Bloch-ISDF `Full-PGG` hits **0.35 eV** 8-insulator band-gap MAE with exact **0.00 eV** metallic safeguards (`ReO3`, `Li`), **3.1×–7.1×** GPU speedups on `Si 4×4×4`, and `3.845 V` on cubic `LiMn2O4` (alongside legacy `TenXC v5` `6.61 s` `NiO` and `0.11 V` 4-cathode MAE). Full timing methodology, XL-BOMD NVE drift, periodic/molecular scaling, and TenXC benchmarks are collected in [Performance Benchmarks](benchmarks.md).

## The Loup ecosystem

<div class="loupdft-ecosystem" markdown>

LoupDFT is the ab initio data-generation and electronic-structure layer of the Loup atomistic simulation stack:

1. **LoupDFT** computes conservative energies, analytical forces, stress tensors, crystal GIPAW / molecular GIAO / correlated TenXC / Curie pNMR shieldings, concurrent multi-cell GPU training batches (`loupdft.concurrent.label`), and pure-MIT cross-engine QM/MACE workflows (`loupdft.qmml`).
2. **LoupGYM** trains and fine-tunes equivariant MACE foundation models and distills fast interatomic potentials natively in C++/CUDA from LoupDFT reference datasets.
3. **[LoupMD](https://fzwingel-ubt.github.io/LoupMD/)** runs production NVE/NVT/NPT molecular dynamics, relaxations, Monte Carlo, and external-field `MACE-POLAR-1` inference on GPU.

</div>

## License and source

LoupDFT is released under the **MIT License** (Copyright &copy; 2026 Fabian Zwingel; see [`LICENSE`](https://github.com/FZWINGEL-UBT/LoupDFT/blob/main/LICENSE) in the repository). Source code, test suites, and build scripts live on [GitHub](https://github.com/FZWINGEL-UBT/LoupDFT).
