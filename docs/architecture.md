---
hide:
  - navigation
---

# Architecture

LoupDFT is a clean-sheet C++20 and CUDA/HIP electronic-structure engine built from the blueprint in `Architecture.md.txt` and tracked step by step in `PLAN.md`. Its central design invariant is that **wavefunctions, densities, potentials, and projectors remain in device memory throughout the self-consistent cycle** — the host reads only eigenvalues, convergence scalars, and small mixing matrices — while every physical operator is isolated inside a strict six-layer dependency hierarchy (`118` C++/CUDA/HIP translation units: `102` `.cu` + `16` `.cpp`) and verified against an independent oracle before any higher layer consumes it.

## Strict L0–L5 layer hierarchy

Source files under `src/` are partitioned into six layers (`L0` through `L5`). A translation unit or header may include headers **only from its own layer or lower layers**. Higher-layer includes are rejected automatically by `tools/check_layers.py` (`make layers`).

```mermaid
flowchart TD
    L5["L5: derived, api\nForces, Stress, NMR\nPeriodic TenXC, C ABI"]
    L4["L4: solvers\nSCF, LOBPCG, Davidson\nCheFSI, Mixer, XL-BOMD"]
    L3["L3: operators\nH psi, FFTs, XC, PAW\nEXX, GTO, Solv, RPA"]
    L2["L2: crystal\nLattice, Symmetry\nG-Spheres, UPF, GIPAW"]
    L1["L1: numerics\nFFT, BLAS, Solvers\nOzaki, Rys 3c & ext1e"]
    L0["L0: core\nArena, Device Pool\ngpu_api.hpp, Comm"]

    L5 --> L4
    L4 --> L3
    L3 --> L2
    L2 --> L1
    L1 --> L0
```

| Layer | Directory | Responsibilities & representative modules |
| --- | --- | --- |
| **L0** | `src/core` | Static VRAM arena (`arena`), GPU context & process-wide device/communicator pool (`device`), CUDA/HIP portability boundary (`gpu_api.hpp`, `gpu_handles.hpp`), single-process multi-GPU communicator with overlapped startup & idle group reuse (`comm`), deterministic `parallel_for` / reductions (`parallel_for.cuh`), timers (`profiler`, `phase_timer`), complex/3×3 types (`types`, `mat3`, `constants`, `error`). |
| **L1** | `src/numerics` | Batched 3D/2D/1D FFT wrappers (`fft3d`), strided batched BLAS (`blas`), vendor dense-solver backends (`dense_solver_cuda.cu`, `dense_solver_rocm.cu`, `dense_batched.cu`, incl. `cholesky_upper_inv_real`), runtime-loaded CPU OpenBLAS (`host_lapack`), Ozaki INT8→FP64 real & stacked 56-bit complex GEMM (`ozaki`), MRCQR trigonometric sketch (`sketch`), Gaussian Rys & 3-center Coulomb integrals (`gto_rys`, `gto_coulomb`, `direct_gaussian`), unified 1e Rys external-potential engine (`gto_ext1e`: bare/smeared charges & dipoles, fields, Hessian/spin-dipole, GIAO $H^{(1,B)}$, QM gradients, RI far-field, Pauli walls), Gaunt coefficients (`gaunt`), Simpson quadrature, radial splines, and special functions. |
| **L2** | `src/crystal` | Direct/reciprocal lattice (`lattice`), native crystal space-group finder with slab $z$-fixing / 2D subgroup filters & irreducible k-meshes (`symmetry`), bucket-sorted cutoff spheres (`gsphere`), unified padded `[N_kspin, N_band_pad, N_pw_pad]` plane-wave basis (`pw_basis`), UPF v2 NC/US/PAW reader (`species`), GIPAW reconstruction data (`gipaw`), atomic form factors (`form_factors`), atom lists (`atom_list`), and molecular shell setup (`molecular_setup`, `molecular_tables.hpp`). |
| **L3** | `src/operators` | **Plane-wave:** 3D & Parry 2D Ewald sum (`ewald`, host OpenMP), ionic fields (`ionic_fields`), Hartree & effective potential (`effective_potential`), self-consistent $z$-dipole correction & vacuum-level extraction (`dipole`), Sohier 2D Coulomb truncation (`coulomb_2d`), generated XC kernels (`xc_generated.hpp`, `xc_r2scan_generated.hpp`, `xc_sr.hpp`, `xc_sr_v7.hpp` incl. ITYH `sr-r2SCAN`, `v7.1` exact UEG calibration & spin-polarized SR-XC, `xc_grid`), nonlocal & real-space projectors (`nonlocal`, `nonlocal_rs`), ultrasoft augmentation (`augmentation`), PAW one-center host/device evaluators (`paw`, `paw_xc_device`), Dudarev DFT+U (`hubbard`, `ortho_atomic`), plane-wave `H psi` & density (`hamiltonian`, `density`, `rho_grid`, `wave_fft`, `symmetrizer`), generated register x-FFT kernels (`fused_x`, `fused_x_generated.cuh`, `fused_x_108.cuh`, `block_fft108.cuh`, `plane_fft108.cuh`), periodic exact exchange & quadrupole zero-mode (`periodic_exchange`), and $O(N \log N)$ periodic rVV10 (`periodic_rvv10`).<br>**Molecular GTO, Solvation, TenXC v6/v7.1 & Correlated NMR:** DF/LDF/COSX/grid & gradients (`gto_df`, `gto_df_grad`, `gto_fit.cuh`, `gto_exchange.cuh`, `gto_ldf`, `gto_snk`, `gto_grid` with batched Ozaki, `gto_grid_grad`), device-resident SCF & DIIS (`gto_scf`, `gto_scf_diis`), GPU 3-field CPHF (`gto_cphf`), GPU GIAO core & nuclear integrals (`gto_magnetic`), multi-GPU molecular distribution (`gto_mgpu`), RKS/UKS RI-dRPA / canonical & fused RI-MP2 / AC-SOSEX & AXK (`gto_rpa`), $O(N^3)/O(N^4)$ AO-LS-THC / OV-BOMP (`gto_thc`, `gto_rpa_thc`), `TenXC v7.1` Dyson ph-RPA + Iso-PGG + $\sigma^2$-regularized MR-OS-MP2 / MR-OS-Ring (`gto_dyson_rpa`), native CUDA correlated GIAO NMR (`gto_rpa_nmr`, `gto_v7_nmr`), GPU implicit solvation & Thole PE (`gto_solvation`: `GtoPcm`, `GtoDdCosmo`, `GtoPe`), and standalone molecular helpers (`molecular_grid`, `molecular_d3`, `molecular_wb97m.hpp`). |
| **L4** | `src/solvers` | SCF loop, warm restarts & XL-BOMD (`scf`, `scf_check`), Grassmann & ensemble direct minimization (`scf_direct`, `scf_direct_ensemble`), batched eigensolvers (`lobpcg` with `LobpcgSearch` combined reductions, `lobpcg_mixed` with FP64 rank-loss restart, `davidson`, `chefsi`, `rmm_diis`), three-tier orthogonalization ladder (`subspace`), occupations & five smearings (`occupations`), Anderson / Kerker / LDOS / Resta dielectric / FCC-resolved mixer (`mixer`), starting guesses (`start_guess`, `random_start`), host-backed k-point windows (`kwindows`), and molecular SCF (`molecular_scf`). |
| **L5** | `src/derived`, `src/api` | **`src/derived`:** Analytical forces (`forces`), stress tensor (`stress`), shared derivative contractions (`shared_terms`), crystal GIPAW NMR (`nmr`, `nmr_current.cuh`), plane-wave transition Grams & finite-band response (`periodic_gram`, `periodic_response`), G-space LR-dRPA / Bloch-ISDF / 3D $k$-FFT SOSEX (`periodic_rpa_gspace`, `periodic_isdf`), and `TenXC v7.1` periodic `SEX-1shot` + `Full-PGG`/`PGG+UEG` + `rSE(∞)` + `MR-OS-Ring` (`periodic_dyson_v7`).<br>**`src/api`:** System orchestration (`system`, `system_ops`, `system_packed`, `system_nmr`), Periodic EXX/GKS/`TenXC v4–v7.1` drivers & `LrBandExchange` (`system_exx`, `system_tenxc`, `tenxc_local`, `periodic_gks`, `periodic_gks_pw`, `periodic_tenxc_v4`, `periodic_tenxc_v6`, `periodic_tenxc_v7`), C ABI entry points (`capi_system`, `gto_api`, `gto_solv_api`, `molecular_label`, `guard`), and operator-level test hooks (`test_hooks_*`). |

`tools/check_layers.py` checks every `.hpp`, `.cuh`, `.cu`, `.cpp`, and `.h` file under `src/` with a single regex over `#include "<layer>/"` statements and fails the build if any file includes a layer with a higher index (`derived` and `api` both sit at L5).

## Public C ABI Headers & Python Package Map

The shared library `libloupdft.so` exposes **four C headers** under `include/` (documented in [C API Reference](reference/c-api.md)) consumed by the Python package under `loupdft/` (documented in [Python API Reference](reference/api.md)):

| C Header (`include/`) | Scope |
| --- | --- |
| `include/loupdft.h` | Plane-wave `ldft_system` lifecycle, SCF, forces, stress, slab dipole & 2D Coulomb truncation, crystal GIPAW NMR, Periodic EXX / rVV10 / TenXC v4–v7.1, packed labeling, and device pool management. |
| `include/loupdft_gto.h` | Molecular Gaussian `ldft_gto` DF/LDF/COSX fits, device-resident SCF, GPU CPHF, RKS/UKS/mGGA/Dobson-current GIAO NMR, nuclear gradients, VV10, RKS/UKS RI-dRPA/MP2/xring, AO-LS-THC, `TenXC v7.1` Dyson ph-RPA + MR-OS-MP2/Ring, and native CUDA correlated GIAO-TenXC NMR kernels including the [v10 common fit](reference/c-api.md#v10-common-fit). |
| `include/loupdft_solv.h` | Self-contained opaque `ldft_solv` handle (24 C symbols) exposing GPU 1e external-potential integrals (`ext1e`), SwIG C-PCM / COSMO / IEF-PCM / SS(V)PE, $O(N)$ ddCOSMO / ddPCM, and variational Thole PE. |
| `include/loupdft_molecular.h` | Standalone `ldft_molecular_label` entry point for isolated closed-shell $\omega$B97M-D3BJ/def2-TZVPPD (CHNO). |

| Python Package Group (`loupdft/`) | Modules |
| --- | --- |
| **Library loader & reference** | `_lib.py`, `hooks.py`, `pyref/` (in-tree NumPy verification oracle) |
| **Plane-wave DFT & workflows** | `system.py` (`System`, incl. `exx()`, `rvv10()`, `tenxc()`, `tenxc_v4()`, `tenxc_v5()`, `tenxc_v6()`, `tenxc_v7()`, `tenxc_v7_tm()`, `nmr()`, `planar_potential()`), `periodic_tenxc_v7.py`, `calculator.py` (ASE `LoupDFT`), `dispersion.py`, `phonons.py`, `elastic.py`, `folding.py`, `concurrent.py`, `qe.py` |
| **Molecular GTO & optimization** | `gto.py` (`DensityFit`), `gto_scf.py` (`NativeRKS`, `NativeUKS`), `gto_grad.py`, `gto_mgpu.py`, `molecular_opt.py` (`NativeCalculator`, `TenXCCalculator`, `optimize*`), `molecular.py`, `native_molecular.py` |
| **Solvation, embedding & QM/MACE** | `solvation.py` (`SolvEngine`, `ImplicitSolvent`, `Embedding`, `eval_qm_fields`, `eval_spin_dipole_matrix`), `qmml.py` (`PolarMacePolarizer`, `SnapshotNMRPipeline`, `CoupledQMMLMD`, PBC droplet carving, Kabsch alignment, BMS/SEM) |
| **NMR & fifth-rung TenXC** | `molecular_nmr.py` (closed/open-shell GIAO, mGGA/Dobson current, hyperfine, Curie pNMR), `tenxc_v7.py` (`TenXCV7.v10`, `v9`, `v8`, `v8_tm`, `v7_1`, `v7_1_tm`, `v7_0`), `tenxc_v10_solver.py`, `tenxc_v7_nmr.py` & `tenxc_v7_grad.py`, `tenxc.py` (`TenXC.v6`, `TenXC.v4`, `TenXC.screened`), `tenxc_grad.py`, `tenxc_nmr.py` (closed-shell analytic GPU correlated GIAO-TenXC NMR, $\kappa$-MP2, solvated/embedded), `tenxc_nmr_uks.py` (open-shell UKS correlated GIAO NMR, relaxed 1-RDM, hyperfine, Curie pNMR) |

## Static device arena and device pool

### Static VRAM arena (`src/core/arena.*`)

At system commit time, `Arena` performs one upfront `gpuMalloc` sized to hold persistent system state plus peak scratch demand:

- **Persistent buffers** (wavefunctions, densities, potentials, projectors, radial tables) are carved sequentially from the base with 256-byte alignment (guaranteeing cuBLAS 16-byte complex alignment and coalesced loads).
- **Scratch buffers** follow strict LIFO stack discipline via `Arena::Mark` and RAII `ArenaScope`. No `cudaMalloc` or `cudaFree` executes inside the SCF loop, avoiding device-wide synchronization stalls. In the molecular GTO engine, spare arena headroom also hosts **reclaimable** FP32 exchange and grid orbital caches that yield automatically to ordinary scratch (`6765b1b`, `a27127e`).
- **Checked sanitizer mode (`LOUPDFT_ARENA_CHECK=1`):** Used by `tools/sanitize.sh`, checked mode backs every `alloc` with an individual `gpuMalloc` freed when its mark is released, while preserving identical offset accounting. This lets `compute-sanitizer` (`memcheck`, `initcheck`, `racecheck`, `synccheck`) detect out-of-bounds accesses and uninitialized reads inside recycled scratch regions.

### Device context and process-wide pool (`src/core/device.*`)

Each `Device` owns one `Arena`, one non-blocking GPU stream, BLAS and dense-solver handles, a deterministic reduction buffer (`kReduceBlocks = 1024` fixed blocks so floating-point reductions sum in identical order run to run), a 1 MiB page-locked bounce buffer (`kBounceBytes`) avoiding driver-wide staging locks on small host transfers, and a per-device FFT plan cache (up to 64 plans and 256 MiB of dedicated plan work areas).

When a small `System` closes (arena + plan work areas $\le \tfrac{1}{16}$ of GPU memory), its `Device` is recycled into a process-wide pool (capped at 8 devices and $\tfrac{1}{8}$ of GPU memory) instead of being destroyed. Reusing a pooled device cuts small-cell system creation on an RTX 4000 Ada from 11.9–14.9 ms down to 3.1–6.3 ms and tear-down from 1.2 ms to 0.02 ms, accelerating multi-threaded training-set labeling (`loupdft.concurrent.label`). The pool also retains at most one idle multi-GPU NCCL/RCCL communicator group for repeated same-order calls (`7df402b`). Set `LOUPDFT_DEVICE_POOL=0` to disable pooling or call `loupdft.release_cached_devices()` to free pooled devices and cached communicators on demand.

## Basis layout, Gamma arithmetic, and host LAPACK

- **Unified padded tensor layout:** Across irreducible k-points, plane-wave sphere sizes $N_{\mathrm{pw}}(\mathbf{k})$ vary by only ~0.4%–5.5%. LoupDFT pads all channels of a crystal to a uniform `npw_pad` (`[N_kspin, N_band_pad, N_pw_pad]`), placing explicit zeros in padded entries and sentinel `-1` indices in FFT scatter maps so strided batched GEMMs execute across all `(k, spin)` channels in one launch.
- **Real $\Gamma$-point wavefunctions (`real_gamma`):** When $\Gamma$ is the sole k-point, the engine automatically exploits $\psi(-\mathbf{G}) = \psi^*(\mathbf{G})$: half the plane-wave coefficients are stored, two real wavefunctions share one complex FFT box (or $(\psi, T\psi)$ share one box for meta-GGAs), and subspace/projector products run as real BLAS GEMMs (including with DFT+U).
- **Host LAPACK for small projected solves (`src/numerics/host_lapack.cpp`):** Projected Rayleigh–Ritz eigenproblems and Cholesky solves of a few dozen rows incur high GPU launch overhead in cuSOLVER/rocSOLVER. When an OpenBLAS library is available (auto-discovered from installed SciPy/NumPy wheels via `loupdft._lib.bundled_lapack()`, or configured via `LOUPDFT_LAPACK`), small dense problems execute single-threaded on the host in a fraction of the GPU latency.

## Precision schedule and Ozaki fixed-point emulation

Consumer and workstation GPUs (Ada Lovelace, workstation Blackwell) offer 32×–64× higher FP32 throughput than native FP64. LoupDFT reaches full double-precision accuracy without paying native FP64 costs across the entire SCF:

1. **Early SCF in FP32 (`Lobpcg<float>`):** Wavefunctions evolve in single precision until the density residual $\|\rho_{\mathrm{out}} - \rho_{\mathrm{in}}\|_1 / N_e$ drops below `fp32_until` (default `1e-4`) or stops improving.
2. **Mixed-precision tail (`LobpcgMixed`):** Wavefunctions $X$ promote to FP64 Ritz vectors while preconditioned search directions $(W, P)$ remain FP32 and shrink (`shrink=1`) to only bands that still have non-negligible residuals. On update rank loss, `LobpcgMixed` rejects the singular block collectively across GPUs and restarts in double precision from the last accepted vectors (`6e2a676`). On the RTX 4000 Ada, this precision schedule plus real $\Gamma$ wavefunctions and fused FFTs reduces Si64 PBE cold SCF from 34 s (all-FP64) to 2.2 s (and 0.78 s with subsequent kernel and solver optimizations) while matching all-FP64 to $2.2 \times 10^{-12}\ \mathrm{eV/atom}$ and $1.9 \times 10^{-8}\ \text{eV/Å}$ on Si216 (`PLAN.md` §11).
3. **Always-FP64 physical fields and convergence:** Electron density $\rho(\mathbf{r})$, kinetic energy density $\tau(\mathbf{r})$, XC kernels, Hartree/local potentials, Anderson/LDOS/dielectric mixing, forces, stress, and the convergence criterion always execute in FP64. Steps whose eigenvector residual exceeds `eig_noise_ratio` (default `5.0`) times the density residual are repeated at the same potential in FP64 rather than polluting the mixer history.
4. **Per-product cuBLAS FP64 fixed-point emulation (CUDA 13):** With the default `gemm_emulation=3`, `Device::calibrate_gemm_emulation()` runs a ~0.1 s benchmark once per process to find the exact `m * n * k` multiply-add crossover where cuBLAS fixed-point Tensor Core emulation beats native FP64 on the active card. Every double-precision BLAS wrapper brackets individual calls with `begin_gemm(work)` / `end_gemm()`, emulating only large products while leaving small products in native FP64. In the molecular GTO, correlated NMR (`gto_rpa_nmr`), and Periodic TenXC v5 engines, an explicit INT8→FP64 Ozaki slicer (`src/numerics/ozaki.cu`, supporting real and stacked 56-bit complex GEMMs, controlled by `LOUPDFT_OZAKI`) likewise accelerates FP64 contractions on slow-FP64 cards.
5. **Three-tier orthogonalization ladder (`src/solvers/subspace.cu`):** Wavefunction blocks orthonormalize via CholQR2 while the factor's diagonal ratio stays safe ($<10^6$ in FP64, $<10^2$ in FP32), escalating automatically to MRCQR (a double-precision subsampled randomized trigonometric sketch via cuFFT in `src/numerics/sketch.cu` with host thin-QR plus one CholQR pass) and finally shifted CholQR. The ladder is gated up to condition number $\kappa_2 = 10^{14}$ and exact duplicate columns.

## Code generators: `fftgen` and `xcgen`

Generated headers are committed to `src/operators/`, so ordinary builds never invoke Python generators. Both generators include `--check` and `--selftest` modes for developer verification ([Development](development.md)).

### Pruned and fused register FFTs (`tools/fftgen/gen_fused_x.py`)

Standard 3D FFTs waste bandwidth transforming empty zero-padded slabs outside the cutoff sphere and making multiple global-memory round trips between the inverse FFT, potential multiplication, and forward FFT. LoupDFT splits wavefunction transforms into two stages:

1. **Occupied-slab 2D `y–z` transforms** via cuFFT/hipFFT strictly over the slabs $|m_x| \le m_x^{\max}$ occupied by the cutoff sphere.
2. **Generated register-resident 1D `x` kernels (`src/operators/fused_x_generated.cuh`):** Each thread (or lane group) loads only the occupied `x` coefficients into registers, runs an inverse mixed-radix decimation-in-frequency FFT, applies the local potential $V_{\mathrm{loc}}(\mathbf{r})$ (and for r²SCAN meta-GGAs, the paired $(\psi, T\psi)$ local + $v_\tau$ operator via 32-lane shuffles — two grids with k-points or one complex grid at $\Gamma$, instead of four Cartesian-gradient transforms), runs the conjugate-transpose forward FFT, and stores back only the occupied slabs.

The generator emits kernels for **24 2-3-5 smooth line lengths** from 16 to 108 (`16, 18, 20, 24, 25, 27, 30, 32, 36, 40, 45, 48, 50, 54, 60, 64, 72, 75, 80, 81, 90, 96, 100, 108`), including lane-split cooperative variants (`coop_x_line_<n>` over 2 or 4 lanes via `shfl_xor32` for even lengths $\ge 40$ to prevent register spilling). For $108^3$ grids, hand-written kernels in `fused_x_108.cuh`, `block_fft108.cuh`, and the 93 KiB shared-memory FP32 `y–z` plane transform `plane_fft108.cuh` can be selected with `LDFT_FFT108_COOP`. Lengths outside the generated set fall back seamlessly to library transforms.

Inverse-only variants (`fused_x_density*`) accumulate $\rho(\mathbf{r})$ and $\tau(\mathbf{r})$ directly in FP64 into `ngroup` partial arrays assigned deterministically by `j % ngroup` — eliminating atomic scatter contention and guaranteeing bitwise-identical densities from run to run.

### Fused XC kernel generators (`tools/xcgen/`)

All exchange-correlation evaluators are generated at build/dev time as templated straight-line `__host__ __device__` C++ headers verified point-by-point against Libxc 7 across 200,000 random samples:

| Generator | Output header | Design |
| --- | --- | --- |
| `tools/xcgen/gen_xc.py` | `src/operators/xc_generated.hpp` | SymPy symbolic differentiation + CSE for LDA (PZ81, PW92 / `pw_mod`, `pw_qe`) and PBE (spin-polarized and dedicated zero-polarization `_u` kernels). Templated over real type `R` (FP64 everywhere except `PawXcDevice` single-precision early steps). |
| `tools/xcgen/gen_r2scan.py` | `src/operators/xc_r2scan_generated.hpp` | DAG-based reverse-mode differentiation sharing natural intermediate variables ($k_F$, reduced gradient $p$, spin scaling, regularized $\bar{\alpha}$) using `cbrt`, `expm1`, `log1p`, and Horner switching polynomials. 4.2–4.3× faster than naive SymPy CSE and accurate to $2 \times 10^{-14}$ in low-density vacuum tails. |
| `tools/xcgen/gen_wb97m.py` | `src/operators/molecular_wb97m.hpp` | Closed-shell semilocal $\omega$B97M functional for molecular calculations. |

## GPU portability boundary (CUDA & ROCm / HIP)

LoupDFT isolates vendor GPU APIs behind exactly **two** boundaries, with zero inline PTX, zero `mma`/`wmma` intrinsics, and no cuFFTDx/cuBLASDx dependencies:

1. **`src/core/gpu_api.hpp` & `src/core/gpu_handles.hpp` (L0):** The sole header that includes `<cuda_runtime.h>` / `<cublas_v2.h>` / `<cufft.h>` or, under `-DLDFT_HIP`, `<hip/hip_runtime.h>` / `<hipblas/hipblas.h>` / `<hipfft/hipfft.h>`. It maps every runtime, graph, BLAS (`gpublas*`), and FFT (`gpufft*`) call by macro so the CUDA build compiles verbatim with zero abstraction overhead. It also provides:
    - **Wave-size-independent 32-lane primitives:** `shfl_xor32`, `sync32`, and `ballot32` confine all lane exchanges to 32-thread groups on both NVIDIA/RDNA wave32 and AMD CDNA wave64 hardware (no raw `0xffffffff` masks or `__shfl*_sync` appear anywhere else in `src/`).
    - **Throughput ratio query:** `gpu_fp64_ratio` reads `cudaDevAttrSingleToDoublePrecisionPerfRatio` on CUDA and maps AMD `gcnArchName` prefixes (`gfx90a` → 1, `gfx908`/`gfx94x`/`gfx95x` → 2, `gfx10x` → 16, `gfx11x`/`gfx12x` → 32) on HIP.
    - **HIP register budgeting:** `LDFT_HIP_BOUNDS(n)` expands to `__launch_bounds__(n)` under HIP (preventing HIP-Clang from assuming 1024-thread blocks and spilling CDNA VGPRs) and is empty under CUDA.
    - **GEMM emulation fallback:** `LDFT_GEMM_EMULATION` is `1` on CUDA and `0` on HIP (CDNA executes native FP64 on matrix cores).
2. **`src/numerics/dense_solver.hpp` (L1):** Dispatches GPU LAPACK routines to **`src/numerics/dense_solver_cuda.cu`** (cuSOLVER 64-bit generic `XsyevBatched`/`Xsyevd`/`Xsyevdx`/`Xpotrf`/`Xtrtri` plus `ZpotrfBatched`/`Dsygvd`/`cholesky_upper_inv_real`) or **`src/numerics/dense_solver_rocm.cu`** (rocSOLVER via the device's rocBLAS handle, with explicit status checks). Each backend file compiles empty on the other platform.

See [Multi-GPU & ROCm/HIP](guide/multi-gpu-and-rocm.md) for single-process multi-GPU communication (`src/core/comm.*`), `gto_mgpu`, `tools/package_rocm_nmr.sh`, and the current compile-only verification status of the HIP build.

## Molecular GTO, Solvation, NMR, and TenXC inside the same engine

Rather than maintaining separate codebases, LoupDFT's molecular, solvation, response, and fifth-rung capabilities reuse the exact L0–L5 infrastructure:

- **[TenXC v11 & v10](tenxc.md):** `molecular_nmr.shielding` routes `xc="tenxc-v11"` through `tenxc_v11.two_level_shielding` (two levels sharing one GPU-built H-lean radial-preserving grid, cached common-window fitting matrix and warm-started density, plus per-fit FP32 3-center Coulomb/GIAO Rys integrals in `gto_coulomb.cu`, FP32 `vxc_giao`/`fxc_giao` SGEMMs in `gto_grid.cu`, fixed 6-node tangent Gauss–Legendre quadrature, and `V_lo`/`V_hi` rank reduction with a `1e-5` eigenvalue cutoff in `gto_v7_nmr.cu`) and `xc="tenxc-v10"` directly through `TenXCV7.v10` (with opt-in `fast=True` using 1-FP64-polish SCF and native FP32 SIMT correlated contractions in `gto_v7_nmr.cu` and `gto_df.cu`). Coulomb and windowed exchange share an immutable density-fitting tensor, and `tenxc_v10_solver.py` certifies strict solves against the unmodified FP64 actions (with FP64 fallback on fast inner solves). Single-GPU molecular calculation, independent of the plane-wave solver.

- **Molecular GTO DF-RKS & `NativeUKS` (`src/numerics/gto_*`, `src/operators/gto_*`, `src/solvers/molecular_scf.cu`):** GPU Rys quadrature 3-center Coulomb integrals (full-range $\omega = 0$ and range-separated $\omega \ne 0$, with specialized small-$L$, 224-product slow-FP64 warp, and primitive-sharing kernels), dense compact-row and sparse local density fitting (`gto_df`, `gto_ldf`), GPU seminumerical exchange (`gto_snk`), device-resident SCF & Pulay DIIS (`gto_scf`, `gto_scf_diis`), Becke-grid RKS/UKS/mGGA/SR-XC & nuclear gradients (`gto_grid`, `gto_grid_grad`), and robust RI-JK nuclear gradients (`gto_df_grad`).
- **Implicit Solvation, Polarizable Embedding & QM/MACE (`src/numerics/gto_ext1e.*`, `src/operators/gto_solvation.*`, `src/api/gto_solv_api.cu`, `loupdft/solvation.py`, `loupdft/qmml.py`):** Dedicated GPU 1e external-potential Rys engine powering SwIG C-PCM / COSMO / IEF-PCM / SS(V)PE / SMD, $O(N)$ ddCOSMO / ddPCM, variational Thole PE, Lagrange charge-constrained RI far-field embedding, and bidirectional `MACE-POLAR-1` QM/MACE workflows ([Solvation, Embedding & QM/MACE](guide/solvation-and-qmml.md)).
- **Crystal GIPAW & Molecular GIAO / pNMR (`src/crystal/gipaw.cpp`, `src/derived/nmr.cu`, `src/operators/gto_{cphf,magnetic,rpa_nmr}.cu`, `loupdft/{molecular_nmr,tenxc_nmr,tenxc_nmr_uks}.py`):** Crystal GIPAW runs shifted-k linear-response CG, occupied-space Newton corrections (`nmr_eig`), and rank-local induced atomic field contractions across 1–4 GPUs; molecular GIAO combines GPU 3-field CPHF (`gto_cphf`), GPU core/nuclear magnetic integrals (`gto_magnetic`), Dobson c-mGGA current-density kernels, open-shell hyperfine & Curie pNMR, and native CUDA correlated GIAO-TenXC NMR (`gto_rpa_nmr`).
- **Molecular & Periodic `TenXC v8` (`loupdft/{tenxc_v7,tenxc_v7_nmr,tenxc_v7_grad,periodic_tenxc_v7}.py`, `src/operators/{gto_dyson_rpa,gto_v7_nmr,gto_df,xc_sr_v7}.*`, `src/derived/periodic_dyson_v7.*`, `src/api/periodic_tenxc_v7.*`):** Molecular **`TenXCV7.v8`** (`v8_tm`) pairs self-consistent `r2SCANh` with unified tiled-RI / $\Theta$-only AO-LS-THC `Iso-PGG` LR-ph-Dyson + zero-$\sigma^2$ `Log-RPA` OS-MR + unitarily-invariant `1A-i` open-shell LR-AC-SOSEX + universal $\beta$-scaled 3D-UEG calibration (`xc_sr_v7.hpp`), plus native CUDA `ralda_mode=2` correlated GIAO NMR (`gto_v7_nmr.cu`, zero 4-index tensors) and complete RI/THC analytic nuclear gradients (`tenxc_v7_grad.py`). Periodic **`System.tenxc_v7()`** (`tenxc_v7_tm()`) delivers `a_sr=0.0` `SEX-1shot` / damped Pulay `SEX-SCF` + Level-1/Level-2 IBZ+ISDF `5×–8×` acceleration (`symmetry=True`) + Bloch-ISDF `Full-PGG` + resummed metallic `rSE(∞)` + optional `MR-OS-Ring` + production `nspin=1/2` analytic forces & 6-component Cauchy stress ([TenXC API](reference/api.md#tenxc-functional)).
