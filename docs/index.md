---
hide:
  - navigation
---

<div class="loupdft-hero" markdown>

# LoupDFT

A GPU-native C++20 and CUDA electronic-structure engine that keeps the entire plane-wave Kohn-Sham self-consistent cycle on one GPU, paired with a native GPU Gaussian-type orbital (GTO) molecular engine, crystal GIPAW and molecular GIAO NMR shielding, and the experimental TenXC fifth-rung functional.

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
    LoupDFT is built layer by layer with every operator gated against independent oracles ([Oracle Verification](verification.md)), but several features remain outside its verified scope — including external-oracle verification of PAW/ultrasoft meta-GGAs, hardware execution of the AMD ROCm/HIP port, hybrid functionals in plane waves, and post-SCF forces for TenXC. Read [Limitations & Roadmap](limitations.md) before relying on it for production studies.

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

See the [Quickstart](quickstart.md) for runnable examples covering plane-wave SCF, ASE, native molecular GTO SCF and nuclear gradients, crystal GIPAW and molecular GIAO NMR, and `TenXC.screened`.

## Core capabilities

<div class="grid cards" markdown>

-   **Plane-Wave Periodic DFT**

    ---

    Norm-conserving, ultrasoft, and PAW datasets (UPF v2), generated LDA/PBE/r²SCAN kernels matching Libxc 7, collinear spin polarization, space-group symmetry reduction, asymmetric-slab dipole correction & 2D Coulomb truncation (with work functions and planar potentials), Dudarev [DFT+U](guide/dft-plus-u.md) (`atomic` and `ortho-atomic`), batched [eigensolvers & mixing](guide/solvers-and-mixing.md), [warm restarts & XL-BOMD](guide/restarts-and-xlbomd.md), and [ASE workflows](guide/workflows-and-ase.md).

    [Plane-Wave Guide](guide/plane-wave.md)

-   **Molecular GTO & DF-RKS**

    ---

    GPU-native closed-shell Gaussian Kohn-Sham SCF (`NativeRKS`) for HF, LDA, PBE, and PBE0 with dense density fitting, sparse local density fitting (`LDF`), GPU seminumerical exchange (`COSX`), analytic nuclear gradients (`nuc_grad`), and ASE molecular geometry optimization.

    [Molecular GTO Guide](guide/molecular-gto.md)

-   **NMR Shielding (GIPAW & GIAO)**

    ---

    All-electron chemical shielding tensors in ppm for both periodic solids via crystal GIPAW (`System.nmr`, gated against QE-GIPAW on NC, US, and PAW sets) and closed-shell molecules via GPU-native GIAO CPHF (`loupdft.molecular_nmr`, gated against PySCF and ORCA).

    [NMR Shielding Guide](guide/nmr.md)

-   **TenXC Functional**

    ---

    Experimental GPU-native range-separated hybrid SCF paired with post-SCF long-range direct RPA, semi-canonical singles (`lr-rSE`), opposite-spin correlation (`sr_cross` and pure `erfc`), optional exchange rings (`AC-SOSEX`/`AXK`), and the opt-in `TenXC.screened` energy preset.

    [TenXC Deep Dive](tenxc.md)

-   **Multi-GPU & ROCm / HIP**

    ---

    Single-process multi-GPU execution for plane-wave SCF, crystal GIPAW NMR, and explicit TenXC response-node partitioning (`response_gpus`), plus a vendor-isolated AMD ROCm/HIP build (`tools/build_hip.sh`, compile-verified; AMD hardware run pending).

    [Multi-GPU & ROCm Guide](guide/multi-gpu-and-rocm.md)

-   **Verification & Benchmarks**

    ---

    Every layer is checked against independent oracles (NumPy `pyref`, Libxc 7, Quantum ESPRESSO 7.5/7.6, QE-GIPAW, PySCF/ORCA, and finite differences) and timed end to end on RTX 4000 Ada and A100 hardware.

    [Benchmarks](benchmarks.md) &middot; [Verification](verification.md)

</div>

## Measured performance snapshot

Cold-start plane-wave SCF to $10^{-9}\ \mathrm{Ha/atom}$ on one **NVIDIA RTX 4000 Ada (20 GB)** (medians of five starts):

| System | PBE | r²SCAN |
| --- | ---: | ---: |
| Si, 64 atoms, $\Gamma$, 153 bands, 23.6k PWs | 0.78 s | 0.90 s |
| Si, 216 atoms, $\Gamma$, 518 bands, 79.5k PWs | 9.8 s | 10.2 s |
| LiF, 64 atoms, 30 Ha cutoff | 1.18 s | 1.50 s |
| Li, 54 atoms (metal) | 0.72 s | — |
| Si, 8 atoms, $3 \times 3 \times 3$ mesh with symmetry | — | 0.30 s |
| Si, 2 atoms, $8 \times 8 \times 8$ mesh (29 k-points) | — | 0.10 s |

On one **NVIDIA A100 SXM4 (40 GB)** against Quantum ESPRESSO 7.6's GPU build at equal force accuracy, LoupDFT reaches **1.9×–3.5×** faster SCF (**2.2×–4.0×** whole-call speedups including setup, forces, and stress) across Si64, LiF64, Li54, and Si216. Full timing methodology, XL-BOMD NVE drift, molecular GTO/NMR timings, and TenXC records are collected in [Performance Benchmarks](benchmarks.md).

## The Loup ecosystem

<div class="loupdft-ecosystem" markdown>

LoupDFT is the ab initio data-generation and electronic-structure layer of the Loup atomistic simulation stack:

1. **LoupDFT** computes conservative energies, analytical forces, stress tensors, NMR shieldings, and concurrent multi-cell GPU training batches (`loupdft.concurrent.label`, with recycled device contexts for 3–6 ms small-cell startup).
2. **LoupGYM** trains and fine-tunes equivariant MACE foundation models and distills fast interatomic potentials natively in C++/CUDA from LoupDFT reference datasets.
3. **[LoupMD](https://fzwingel-ubt.github.io/LoupMD/)** runs production NVE/NVT/NPT molecular dynamics, relaxations, and Monte Carlo with the trained potentials on GPU.

</div>

## License and source

LoupDFT is released under the **MIT License** (Copyright &copy; 2026 Fabian Zwingel; see [`LICENSE`](https://github.com/FZWINGEL-UBT/LoupDFT/blob/main/LICENSE) in the repository). Source code, test suites, and build scripts live on [GitHub](https://github.com/FZWINGEL-UBT/LoupDFT).
