# Architecture

LoupDFT is a clean-sheet C++20 and CUDA/HIP electronic-structure engine built from the blueprint in `Architecture.md.txt` and tracked step by step in `PLAN.md`. Its central design invariant is that **wavefunctions, densities, potentials, and projectors remain in device memory throughout the self-consistent cycle** — the host reads only eigenvalues, convergence scalars, and small mixing matrices — while every physical operator is isolated inside a strict six-layer dependency hierarchy and verified against an independent oracle before any higher layer consumes it.

## Strict L0–L5 layer hierarchy

Source files under `src/` are partitioned into six layers (`L0` through `L5`). A translation unit or header may include headers **only from its own layer or lower layers**. Higher-layer includes are rejected automatically by `tools/check_layers.py` (`make layers`).

```mermaid
flowchart TD
    L5["L5: src/derived and src/api (Forces, Stress, GIPAW NMR, C ABI, Test Hooks)"]
    L4["L4: src/solvers (SCF Loop, LOBPCG, Davidson, CheFSI, Mixer, Occupations, Molecular SCF)"]
    L3["L3: src/operators (Hamiltonian, Fused FFTs, XC Kernels, Nonlocal, PAW, DFT+U, GTO DF/COSX/RPA)"]
    L2["L2: src/crystal (Lattice, Space-Group Symmetry, G-Spheres, PW Basis, UPF/GIPAW Species)"]
    L1["L1: src/numerics (cuFFT/hipFFT, BLAS, Dense Solvers, Host LAPACK, Ozaki, Rys 3c Integrals)"]
    L0["L0: src/core (Static Arena, Device Pool, gpu_api.hpp, Comm, parallel_for, Profiler)"]

    L5 --> L4
    L4 --> L3
    L3 --> L2
    L2 --> L1
    L1 --> L0
```

| Layer | Directory | Responsibilities & representative modules |
| --- | --- | --- |
| **L0** | `src/core` | Static VRAM arena (`arena`), GPU context & process-wide device pool (`device`), CUDA/HIP portability boundary (`gpu_api.hpp`, `gpu_handles.hpp`), multi-GPU communicator (`comm`), deterministic `parallel_for` / reductions (`parallel_for.cuh`), timers (`profiler`, `phase_timer`), complex/3×3 types (`types`, `mat3`, `constants`, `error`). |
| **L1** | `src/numerics` | Batched 3D/2D/1D FFT wrappers (`fft3d`), strided batched BLAS (`blas`), vendor dense-solver backends (`dense_solver_cuda.cu`, `dense_solver_rocm.cu`, `dense_batched.cu`), runtime-loaded CPU OpenBLAS (`host_lapack`), Ozaki INT8→FP64 GEMM (`ozaki`), MRCQR trigonometric sketch (`sketch`), Gaussian Rys & 3-center Coulomb integrals (`gto_rys`, `gto_coulomb`, `direct_gaussian`), Gaunt coefficients, Simpson quadrature, radial splines, and special functions. |
| **L2** | `src/crystal` | Direct/reciprocal lattice (`lattice`), native crystal space-group finder & irreducible k-meshes (`symmetry`), bucket-sorted cutoff spheres (`gsphere`), unified padded `[N_kspin, N_band_pad, N_pw_pad]` plane-wave basis (`pw_basis`), UPF v2 NC/US/PAW reader (`species`), GIPAW reconstruction data (`gipaw`), atomic form factors (`form_factors`), atom lists (`atom_list`), and molecular shell setup (`molecular_setup`). |
| **L3** | `src/operators` | Ewald sum (`ewald`, host OpenMP), ionic fields (`ionic_fields`), Hartree & effective potential (`effective_potential`), generated XC kernels (`xc_generated.hpp`, `xc_r2scan_generated.hpp`, `xc_sr.hpp`, `xc_grid`), nonlocal & real-space projectors (`nonlocal`, `nonlocal_rs`), ultrasoft augmentation (`augmentation`), PAW one-center host/device evaluators (`paw`, `paw_xc_device`), Dudarev DFT+U (`hubbard`, `ortho_atomic`), plane-wave `H psi` & density (`hamiltonian`, `density`, `rho_grid`, `wave_fft`, `symmetrizer`), generated register x-FFT kernels (`fused_x`, `fused_x_generated.cuh`, `fused_x_108.cuh`, `block_fft108.cuh`, `plane_fft108.cuh`), and GPU molecular operators (`gto_df`, `gto_df_grad`, `gto_ldf`, `gto_snk`, `gto_grid`, `gto_grid_grad`, `gto_rpa`, `gto_mgpu`, `molecular_grid`, `molecular_d3`, `molecular_wb97m.hpp`). |
| **L4** | `src/solvers` | SCF loop, warm restarts & XL-BOMD (`scf`, `scf_check`), Grassmann & ensemble direct minimization (`scf_direct`, `scf_direct_ensemble`), batched eigensolvers (`lobpcg`, `lobpcg_mixed`, `davidson`, `chefsi`, `rmm_diis`), three-tier orthogonalization ladder (`subspace`), occupations & five smearings (`occupations`), Anderson / Kerker / LDOS / Resta dielectric / FCC-resolved mixer (`mixer`), starting guesses (`start_guess`, `random_start`), host-backed k-point windows (`kwindows`), and molecular SCF (`molecular_scf`). |
| **L5** | `src/derived`, `src/api` | Analytical forces (`forces`), stress tensor (`stress`), shared derivative contractions (`shared_terms`), crystal GIPAW NMR (`nmr`), system orchestration (`system`, `system_ops`, `system_packed`, `system_nmr`), C ABI entry points (`capi_system`, `gto_api`, `molecular_label`, `guard`), and operator-level test hooks (`test_hooks_*`). |

`tools/check_layers.py` checks every `.hpp`, `.cuh`, `.cu`, `.cpp`, and `.h` file under `src/` with a single regex over `#include "<layer>/"` statements and fails the build if any file includes a layer with a higher index (`derived` and `api` both sit at L5).

## Static device arena and device pool

### Static VRAM arena (`src/core/arena.*`)

At system commit time, `Arena` performs one upfront `gpuMalloc` sized to hold persistent system state plus peak scratch demand:

- **Persistent buffers** (wavefunctions, densities, potentials, projectors, radial tables) are carved sequentially from the base with 256-byte alignment (guaranteeing cuBLAS 16-byte complex alignment and coalesced loads).
- **Scratch buffers** follow strict LIFO stack discipline via `Arena::Mark` and RAII `ArenaScope`. No `cudaMalloc` or `cudaFree` executes inside the SCF loop, avoiding device-wide synchronization stalls.
- **Checked sanitizer mode (`LOUPDFT_ARENA_CHECK=1`):** Used by `tools/sanitize.sh`, checked mode backs every `alloc` with an individual `gpuMalloc` freed when its mark is released, while preserving identical offset accounting. This lets `compute-sanitizer` (`memcheck`, `initcheck`, `racecheck`, `synccheck`) detect out-of-bounds accesses and uninitialized reads inside recycled scratch regions.

### Device context and process-wide pool (`src/core/device.*`)

Each `Device` owns one `Arena`, one non-blocking GPU stream, BLAS and dense-solver handles, a deterministic reduction buffer (`kReduceBlocks = 1024` fixed blocks so floating-point reductions sum in identical order run to run), a 1 MiB page-locked bounce buffer (`kBounceBytes`) avoiding driver-wide staging locks on small host transfers, and a per-device FFT plan cache (up to 64 plans and 256 MiB of dedicated plan work areas).

When a small `System` closes (arena + plan work areas $\le \tfrac{1}{16}$ of GPU memory), its `Device` is recycled into a process-wide pool (capped at 8 devices and $\tfrac{1}{8}$ of GPU memory) instead of being destroyed. Reusing a pooled device cuts small-cell system creation on an RTX 4000 Ada from 11.9–14.9 ms down to 3.1–6.3 ms and tear-down from 1.2 ms to 0.02 ms, accelerating multi-threaded training-set labeling (`loupdft.concurrent.label`). Set `LOUPDFT_DEVICE_POOL=0` to disable pooling or call `loupdft.release_cached_devices()` to free pooled memory on demand.

## Basis layout, Gamma arithmetic, and host LAPACK

- **Unified padded tensor layout:** Across irreducible k-points, plane-wave sphere sizes $N_{\mathrm{pw}}(\mathbf{k})$ vary by only ~0.4%–5.5%. LoupDFT pads all channels of a crystal to a uniform `npw_pad` (`[N_kspin, N_band_pad, N_pw_pad]`), placing explicit zeros in padded entries and sentinel `-1` indices in FFT scatter maps so strided batched GEMMs execute across all `(k, spin)` channels in one launch.
- **Real $\Gamma$-point wavefunctions (`real_gamma`):** When $\Gamma$ is the sole k-point, the engine automatically exploits $\psi(-\mathbf{G}) = \psi^*(\mathbf{G})$: half the plane-wave coefficients are stored, two real wavefunctions share one complex FFT box (or $(\psi, T\psi)$ share one box for meta-GGAs), and subspace/projector products run as real BLAS GEMMs (including with DFT+U).
- **Host LAPACK for small projected solves (`src/numerics/host_lapack.cpp`):** Projected Rayleigh-Ritz eigenproblems and Cholesky solves of a few dozen rows incur high GPU launch overhead in cuSOLVER/rocSOLVER. When an OpenBLAS library is available (auto-discovered from installed SciPy/NumPy wheels via `loupdft._lib.bundled_lapack()`, or configured via `LOUPDFT_LAPACK`), small dense problems execute single-threaded on the host in a fraction of the GPU latency.

## Precision schedule and Ozaki fixed-point emulation

Consumer and workstation GPUs (Ada Lovelace, workstation Blackwell) offer 32×–64× higher FP32 throughput than native FP64. LoupDFT reaches full double-precision accuracy without paying native FP64 costs across the entire SCF:

1. **Early SCF in FP32 (`Lobpcg<float>`):** Wavefunctions evolve in single precision until the density residual $\|\rho_{\mathrm{out}} - \rho_{\mathrm{in}}\|_1 / N_e$ drops below `fp32_until` (default `1e-4`) or stops improving.
2. **Mixed-precision tail (`LobpcgMixed`):** Wavefunctions $X$ promote to FP64 Ritz vectors while preconditioned search directions $(W, P)$ remain FP32 and shrink (`shrink=1`) to only bands that still have non-negligible residuals. On the RTX 4000 Ada, this precision schedule plus real $\Gamma$ wavefunctions and fused FFTs reduces Si64 PBE cold SCF from 34 s (all-FP64) to 2.2 s (and 0.78 s with subsequent kernel and solver optimizations) while matching all-FP64 to $2.2 \times 10^{-12}\ \mathrm{eV/atom}$ and $1.9 \times 10^{-8}\ \mathrm{eV/\AA}$ on Si216 (`PLAN.md` §11).
3. **Always-FP64 physical fields and convergence:** Electron density $\rho(\mathbf{r})$, kinetic energy density $\tau(\mathbf{r})$, XC kernels, Hartree/local potentials, Anderson/LDOS/dielectric mixing, forces, stress, and the convergence criterion always execute in FP64. Steps whose eigenvector residual exceeds `eig_noise_ratio` (default `5.0`) times the density residual are repeated at the same potential in FP64 rather than polluting the mixer history.
4. **Per-product cuBLAS FP64 fixed-point emulation (CUDA 13):** With the default `gemm_emulation=3`, `Device::calibrate_gemm_emulation()` runs a ~0.1 s benchmark once per process to find the exact `m * n * k` multiply-add crossover where cuBLAS fixed-point Tensor Core emulation beats native FP64 on the active card. Every double-precision BLAS wrapper brackets individual calls with `begin_gemm(work)` / `end_gemm()`, emulating only large products (for example, large supercell projections and rotations) while leaving small products in native FP64. In the molecular GTO and TenXC engines, an explicit INT8→FP64 Ozaki slicer (`src/numerics/ozaki.cu`, controlled by `LOUPDFT_OZAKI`) likewise accelerates FP64 contractions on slow-FP64 cards.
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
2. **`src/numerics/dense_solver.hpp` (L1):** Dispatches GPU LAPACK routines to **`src/numerics/dense_solver_cuda.cu`** (cuSOLVER 64-bit generic `XsyevBatched`/`Xsyevd`/`Xsyevdx`/`Xpotrf`/`Xtrtri` plus legacy `ZpotrfBatched`/`Dsygvd`) or **`src/numerics/dense_solver_rocm.cu`** (rocSOLVER via the device's rocBLAS handle). Each backend file compiles empty on the other platform.

See [Multi-GPU & ROCm/HIP](guide/multi-gpu-and-rocm.md) for single-process multi-GPU communication (`src/core/comm.*`), `gto_mgpu`, and the current compile-only verification status of the HIP build.

## Molecular GTO, NMR, and TenXC inside the same engine

Rather than maintaining separate codebases, LoupDFT's molecular and response capabilities reuse the exact L0–L5 infrastructure:

- **Molecular GTO & DF-RKS (`src/numerics/gto_*`, `src/operators/gto_*`, `src/solvers/molecular_scf.cu`):** GPU Rys quadrature 3-center Coulomb integrals (full-range $\omega = 0$ and range-separated $\omega \ne 0$, with specialized small-$L$ and warp kernels), dense and sparse local density fitting (`gto_df`, `gto_ldf`), GPU seminumerical exchange (`gto_snk`), Becke-grid XC and gradients (`gto_grid`, `gto_grid_grad`), and robust RI-JK nuclear gradients (`gto_df_grad`).
- **NMR shielding:** Crystal GIPAW (`src/crystal/gipaw.cpp`, `src/derived/nmr.cu`, `src/api/system_nmr.cu`) runs shifted-k linear-response CG and rank-local induced atomic field contractions directly on the plane-wave operators; molecular GIAO (`loupdft/molecular_nmr.py`) reuses the native GPU GTO density-fitting and grid-XC kernels for GIAO derivatives and CPHF exchange.
- **TenXC (`loupdft/tenxc.py`, `src/operators/gto_rpa.cu`, `src/operators/xc_sr.hpp`, `src/operators/gto_mgpu.cu`):** Builds range-separated `DensityFit(omega=mu)` and `sr-r2SCAN`/`sr-PBE` XC on top of the same GPU GTO engine, then evaluates Sylvester RI-lr-dRPA, opposite-spin correlation, and optional exchange rings on one or more explicitly placed GPUs.
