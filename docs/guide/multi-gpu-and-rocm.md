# Multi-GPU Execution & ROCm / HIP Backend

LoupDFT is built primarily as a single-GPU engine, with single-process multi-GPU parallelism for plane-wave SCF, crystal GIPAW NMR, molecular GTO DF/COSX/NMR, and TenXC correlation quadrature, plus a single-source AMD ROCm / HIP build path.

## Single-Process Multi-GPU Execution Model

Multi-GPU execution (`src/core/comm.{hpp,cu}`) runs inside **one Python process with one host thread per GPU ("rank")** managed by `RankThreads`:

- Each rank binds to its assigned GPU via `gpuSetDevice` and owns a dedicated `Device` instance (CUDA/HIP stream, BLAS and solver handles, and VRAM arena).
- **No MPI and no multi-node execution.** Multi-node operation would require an external launcher and NCCL unique-ID exchange, which are not implemented (see [Limitations & Roadmap](../limitations.md)).
- **Zero overhead on one GPU.** Single-GPU runs instantiate no `Comm` object; every multi-GPU hook is guarded by `if (comm_)`, preserving the single-GPU execution path bit for bit.

### Collectives & Backends

`Comm` separates host metadata reductions from device-resident tensor collectives:

| Path | Operations | Mechanism |
| --- | --- | --- |
| **Host collectives** | `allreduce` (`Sum`/`Max`/`Min`), `broadcast`, `allgather` | Shared host-memory slots summed in deterministic rank order so every rank receives identical bits. Used for eigenvalues, `becsum`, Hubbard occupations, force/stress terms, NMR tensors, and loop-steering scalars. |
| **Device collectives (NCCL / RCCL)** | `allreduce_device` (FP64/FP32), `broadcast_device`, `allgather_device` | Opened at runtime via `dlopen` (`libnccl.so.2` / `libnccl.so` on CUDA; `librccl.so.1` / `librccl.so` on ROCm) — no compile-time header or link dependency. Selected automatically when every rank has a distinct physical GPU unless `LOUPDFT_NCCL=0`. |
| **Device collectives (Peer fallback)** | `allreduce_device`, `broadcast_device`, `allgather_device` | Direct `gpuMemcpyPeerAsync` (enabling peer access where hardware supports it) using rank-ordered reduce-scatter and all-gather. Also supports colocated multi-rank testing on a single physical GPU (e.g., `gpus="0,0"` or `"0,0,0"`). |

Set `LOUPDFT_NCCL=1` to strictly require distinct GPUs and a loadable NCCL/RCCL library, or `LOUPDFT_NCCL=0` to force the peer-copy path (see [Environment Variables](../reference/environment.md)).

### Rank-Safe Grouped Dispatch & Error Propagation

Because `ncclCommInitAll` creates blocking communicators, `src/core/comm.cu` enforces a strict rendezvous protocol:

1. **Host rendezvous before submission.** Every rank records its `Request` (buffer pointer, element count, type, root, and any gather segments) and waits at a barrier.
2. **Consistency check & single-issuer grouped launch.** Rank 0 verifies that all ranks agree on collective type, size, root, and segment layouts, acquires a process-wide `vendor_mutex`, and submits every rank's stream inside one `ncclGroupStart` / `ncclGroupEnd` block — with no allocations, CUDA API calls, or C++ exceptions permitted inside the group — followed by `ncclCommGetAsyncError` checks across all communicators.
3. **Abort propagation.** If a rank throws an exception prior to submission, `Comm::abort()` wakes all peer ranks blocked in barriers or collectives so they unwind cleanly instead of deadlocking, and `RankThreads::run` reports the originating rank's error.

!!! note "Exception safety vs. hardware fault tolerance"
    Rendezvous and abort propagation prevent deadlocks from application-level exceptions (such as VRAM arena exhaustion on one rank). They do **not** provide hardware or driver fault tolerance: blocking `ncclCommInitAll`, grouped launches, teardown, or stream waits can still hang on a GPU, driver, or interconnect fault.

### Explicit GPU Placement

| Subsystem | Placement Argument / Environment | Introspection |
| --- | --- | --- |
| Plane-wave `System` | `gpus="0,1,2,3"` or `ngpu=4` (mutually exclusive), `gpu_split="auto"\|"k"\|"bands"`, `gpu_split_rows=0\|1\|2` | `s.gpu_layout` (`backend`, `split`, `ranks`) |
| Molecular GTO (`NativeRKS`, `DensityFit`) | `gpus`: `None` (reads `LOUPDFT_GTO_GPUS`), `int` count (`0..G-1`), `"0,1"` string, `[0, 1]` list, or `[]` (current device, ignoring env) | `mf.fit.gpu_layout`, `mf.fit.mgpu_backend()` |
| TenXC post-SCF correlation | `response_gpus=[0, 1, ...]` on `TenXC`, `TenXC.screened`, or `DensityFit.ri_drpa` | `tx.response_layout` |

---

## What Scales Across GPUs on `main`

### Stage A — Plane-Wave k-Point Pools (`gpu_split="k"`)

Selected automatically when `nk >= ngpu`. Each rank holds a replica of the cell, density grid, potential, and mixer, and owns a contiguous slice of irreducible k-points (all spin channels per k-point) with global k-point weights:

- `random_start` draws each rank's slice from the exact single-GPU random stream (`KSlice`), and eigensolver exit criteria take the group maximum so trajectories follow the 1-GPU run to rounding.
- Per SCF step: eigenvalues are gathered (identical occupations and Fermi level on every rank); output $\rho$, $\tau$, and LDOS are device-allreduced before symmetrization; US/PAW `becsum` and Hubbard occupations are host-summed; loop-steering scalars are broadcast from rank 0.
- Potential, mixing, and PAW one-center terms execute redundantly on each rank (cheaper than distributing small grids).
- Forces and stress sum wavefunction terms across ranks while keeping replicated density terms local.
- **Restrictions:** Incompatible with `k_window` and `direct_min`; requires `nk >= ngpu`.

### Stage B — Plane-Wave Band, Row & Column Splitting (`gpu_split="bands"`)

Selected automatically when `nk < ngpu` (such as $\Gamma$-point supercells):

- **Band-split transforms & density:** `Hamiltonian::apply` and `apply_potential` evaluate each rank's contiguous band slice `[nb * r / G, nb * (r + 1) / G)` and gather products via `Comm::allgather_device`; density accumulation sums partial densities across ranks.
- **Row-split Gram products ($A^H B$):** In `wave_gemm`, when `op_a == 'C'` and $k = N_{\text{pw,pad}}$ with $m n k \cdot \text{batch} \ge 2^{24}$ (or all calls when `gpu_split_rows=2`; `0` disables), each rank computes its plane-wave row slice into scratch and allreduces the $m \times n$ block (FP32 or FP64).
- **Column-split rotations ($A\,\mathrm{op}(B)$):** When `op_a == 'N'`, $m = N_{\text{pw,pad}}$, $n \ge G$, $m n k \cdot \text{batch} \ge 2^{24}$, and $k \ge 256$ (threshold `0` under `gpu_split_rows=2`), each rank writes its output-column slice directly in place into $C$ and gathers contiguous segments via `Comm::allgather_device`. Wired for both LOBPCG and Davidson Rayleigh-Ritz GEMMs.
- **Shared LOBPCG eigenpairs:** By default, for projected problems of order 256 or larger, one rank solves each spin channel. Two spins can solve concurrently. Ranks exchange only the retained Ritz vectors and, when needed, their eigenvalues. Real $\Gamma$ problems transfer only real coefficients. `gpu_split_rows=2` includes small problems and `0` disables sharing.
- **Grouped projections:** Independent search-metric and Rayleigh–Ritz products share a single reduction. If the combined panels do not fit on every rank, the group uses individual products. As with other parallel sums, the reduction order can change.
- **Distributing one matrix (optional CUDA):** Set `LOUPDFT_MG_RITZ_MIN` to a positive matrix order to use a block-cyclic dense eigensolve for single-spin band teams at or above that order. `0` or unset keeps the shared solver. For example, `LOUPDFT_MG_RITZ_MIN=1024` leaves a 518-band initial rotation local to the owner but distributes the 1,554-dimensional projected problem. Requires distinct mutually peer-accessible GPUs, `gpu_split_rows` enabled, and [cuSOLVERMg](https://docs.nvidia.com/cuda/cusolver/index.html#cusolvermgsyevd-deprecated) at build and run time. This optional NVIDIA interface is deprecated. It computes the full spectrum even when only a prefix is needed. An unavailable requested backend raises an error, not a silent fallback. Check `Ritz: distributed dense` with `profile=1` and measure before enabling.
- **Conjugate directions:** With full-width column ownership and no overlap operator, LOBPCG adds the Hamiltonian images on their owners and gathers the sum once. Shrinking search widths and locked bands keep the full exchange.

```python
from loupdft.system import System

with System(
    cell=cell,
    species=["Si_ONCV_PBE-1.1.upf"],
    atom_species=[0] * len(frac),
    frac=frac,
    ecut=15.0,
    kmesh=(4, 4, 4),
    symmetry=True,
    xc="pbe",
    gpus="0,1,2,3",          # or ngpu=4; gpu_split="auto" chooses k-pools here
) as s:
    print(s.gpu_layout)      # {'backend': 'nccl', 'split': 'k', 'ranks': [...]}
    res = s.scf()
```

### Stage C — Crystal GIPAW NMR

Each rank runs `nmr_shielding` over its assigned k-point slice (no k-point depends on another k-point's wavefunctions; time reversal uses the global k-point list):

- Nonzero finite-$q$ shifts solve only the **two transverse directions**, while $q=0$ retains all three directions for the $f$-sum rule and initial guesses (Pickard & Mauri, *Phys. Rev. B* **63**, 245101 (2001)).
- Each rank computes its finite-$G$ Biot-Savart induced magnetic field **locally at the atomic positions** instead of reducing full 3D real-space grids across GPUs. On 9-atom quartz ($45^3$ grid), this reduces the changed field payload per rank from `6,561,000` bytes to `648` bytes (nine `double`s per atom) and cut single-card warmed NMR wall time by `10.0–10.6%` (`db370e3` vs `5b3c193` on RTX 4000 Ada).
- Rank 0 applies the macroscopic sample shape using the global susceptibility, assembles total tensors, and symmetrizes.
- On `main`, multi-GPU GIPAW NMR requires k-point splitting (`nk >= ngpu`); single-k / $\Gamma$-point multi-GPU NMR is developed on the active `mgpu-scaling-16b` branch below.

### Stage D — Molecular GTO DF, COSX & GIAO NMR (`loupdft/gto_mgpu.py`)

For large closed-shell molecules, `NativeRKS(..., gpus=[0, 1, ...])` and `DensityFit(..., gpus=[0, 1, ...])` distribute the dense three-center tensor $B = W(Q|\mu\nu)$ across ranks:

- **Auxiliary partitioning:** Fitted columns of $B$ are distributed cyclically by block across ranks (dividing $B$ VRAM by $G$); raw auxiliary shells are balanced by Cartesian function count.
- **Distributed work:** Coulomb $J$ reduces packed partial $J$ buffers; exchange $K$, cached `exchange_right` factors, GIAO two-electron terms (`giao_jk`), XC grid quadrature (cost-balanced chunks, including incremental modes), and COSX grids all partition across ranks. Steps where $W$ mixes auxiliary indices (`fit_W` at build, $(B C_o) W$ in `giao_jk`) use a ring exchange across ranks. The metric factorization and generalized Fock eigensolve remain on rank 0.
- **Restrictions on distributed GTO fits:** Incompatible with `fit_method="local"`, range-separated (`omega != 0`) or spectrally compressed DF, localized exchange (`k_local`), RPA, host-B/direct placement, and analytic nuclear gradients (`nuc_grad`). XC gradients require LDA or PBE on a single GPU.

### TenXC Quadrature Node Partitioning (`response_gpus`)

`TenXC`, `TenXC.screened`, and `DensityFit.ri_drpa` accept an explicit `response_gpus` list (see [TenXC Functional](../tenxc.md)):

```python
from loupdft.tenxc import TenXC

tx = TenXC.screened(mol, response_gpus=[0, 1])
tx.kernel()
print(tx.response_layout)
```

- **Placement boundary:** SCF and all stored dense fits stay on `response_gpus[0]`. Only the post-SCF correlation legs (imaginary-frequency `lr-dRPA` and Laplace opposite-spin legs) execute across `response_gpus`.
- **Execution:** The root forms $B_{P,ia}$ once per leg; colocated ranks share the buffer while distinct cards copy it (possibly driver-staged). Each rank integrates a disjoint contiguous slice of quadrature nodes and returns scalar energy contributions to the host before screened normalization — **no NCCL collective is required**.
- **Constraints:** Explicit `response_gpus` (even a single ordinal) requires an in-core response at the requested precision (no streaming or lower-precision fallback), `1–1024` ranks with at least one quadrature node per rank in *every* leg (at most 10 ranks for `TenXC.screened`, whose OS legs use 10 Laplace nodes), excludes exchange rings (`xring`), and multi-rank calls exclude custom Ozaki slice counts and `LOUPDFT_GTO_GEMM_EMU`. Automatic Ozaki selection respects each device's own FP64 ratio.
- **Single-card partitioning verification (`38a13c0`, RTX A4000):** Three colocated ranks on `OH⁻/def2-SVP` split 20 frequencies (`6/7/7`) and 10 OS nodes (`3/3/4`) with max component difference `1.39e-17 Ha` (FP32 products) and `3.47e-18 Ha` (FP64) vs one rank.

### Multi-GPU Benchmark Harness (`tools/mgpu_bench.py`)

`tools/mgpu_bench.py` measures cold and warm wall times in fresh subprocesses per `(case, ngpu)` pair, checks exact rank ownership and backend reporting, and asserts parity against the 1-GPU run (`<= 1e-10 Ha` energy, `<= 1e-3 ppm` shielding; TenXC `<= 1e-10 Ha` tight components / `<= 1e-6 Ha` FP32 response components):

```bash
# Default plane-wave and molecular GTO cases across 1, 2, 4 GPUs
python tools/mgpu_bench.py out.json --gpus 1,2,4

# Opt-in TenXC screened cases (not in the default case list)
python tools/mgpu_bench.py tenxc.json --gpus 1,2 --cases tenxc_smoke,ala4_tenxc
```

---

## Active Branch (`mgpu-scaling-16b`): Verified 4× A100-SXM4-40GB Scaling

!!! info "Active branch work — distinct from `main`"
    The measurements and single-k GIPAW NMR capabilities in this section come from the public development branch **`origin/mgpu-scaling-16b`** (`PLAN.md` §§15.4–15.5, 12 Dec 2026) and are **not** yet merged into `main`. They are summarized here to document verified distinct-card 4× A100 scaling alongside `main`.

All runs below used **four distinct NVIDIA A100-SXM4-40GB GPUs** (`sm_80`, CUDA, NCCL `2.30.7`, backend confirmed via `gpu_layout`).

### Plane-Wave SCF Strong Scaling (`PLAN.md` §15.4)

`tools/mgpu_bench.py` inputs, 15 Ha cutoff, `scf_etol=1e-9`, `scf_rtol=1e-7`, SCF wall seconds excluding system setup. Two- and four-card values are medians of four same-process runs per build (ABBA then BAAB in reversed build order; `A = 16b1ba4` on `main`, `B = mgpu-scaling-16b`); the 1-GPU column is a single reference run:

| Case | 1 GPU (B) | 2 GPUs (A) | 2 GPUs (B) | 4 GPUs (A) | 4 GPUs (B) | Scaling (B, 1 → 4) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Si216 Γ` (band + row + col split) | 5.132 s | 3.635 s | 3.647 s | 2.788 s | 2.735 s | **1.88×** |
| `Si64`, 10 irreducible k-points (k-pool) | 6.470 s | 5.242 s | 5.233 s | 3.843 s | 3.849 s | **1.68×** |

Notes and placement caveats:

- `Si216 Γ` converged in 11 SCF steps on 1 GPU and 12 steps on 2–4 GPUs in both builds; `Si64` took 10 steps throughout.
- On 4 GPUs, redundant dense eigensolves still accounted for `0.697 s` of `2.733 s` in the `Si216 Γ` profile, even after skipping gathers on 43 intermediate rotations; no general SCF speedup of `B` over `main` (`A`) was established (within 0.4% on 2-card Γ and k-point runs; 1.9% median shift on 4-card Γ driven by a slow first `A` call).
- Across the plane-wave and crystal NMR cases, the largest energy deviation from 1 GPU was `3.06e-11 Ha`.

### Crystal GIPAW NMR Scaling (`PLAN.md` §§15.4–15.5)

**64-k α-quartz (9 atoms, 25 Ha, `q=0.01`, k-point split):**

- Single-run scaling (§15.4): NMR alone `3.722 / 2.164 / 1.433 s` on `1 / 2 / 4` GPUs (**2.60×**); whole calculation including SCF `4.846 / 3.637 / 2.749 s`; isotropic shielding within `0.000300 ppm` of 1 GPU.
- Follow-up response optimization (`d84c112` vs `e3447ca`, ABBA/BAAB medians of 4 samples, SCF tolerances `1e-10` / `1e-8`, §15.5): on 4 GPUs, first response fell `1.544 → 1.439 s` (`−6.8%` / `−6.7%` in ABBA/BAAB means) and repeat response fell `1.485 → 1.409 s` (`−4.9%` / `−5.0%`). Single-sample 1 / 2 / 4 GPU first response: `3.572 / 2.140 / 1.439 s` (**2.48×**).

**Single-k / $\Gamma$-point GIPAW NMR (new on `mgpu-scaling-16b`, rejected on `main`):**

For a single k-point, `mgpu-scaling-16b` reuses the replicated wavefunctions of the band-split SCF (expanding real half-sphere $\Gamma$ coefficients once, with screened US/PAW couplings), divides independent zero-shift velocity and $L_R Q_R$ columns across ranks (gathering velocity corrections once per refinement round rather than per CG iteration), and assigns each shifted eigensolve and its transverse response to one rank. Under time reversal there are only **3 shifted tasks**, which bounds strong scaling past 3 GPUs:

| Quartz ($\Gamma$-point, median of 2 repeats, NMR response only) | 1 GPU | 2 GPUs | 3 GPUs | 4 GPUs |
| --- | ---: | ---: | ---: | ---: |
| 9 atoms, 25 Ha | 0.339 s | 0.298 s | 0.249 s | 0.254 s |
| 27 atoms (`1×1×3`), 20 Ha, 84 bands | 0.771 s | 0.580 s | **0.367 s** | 0.384 s |

- On 27-atom quartz, the 3-GPU run split 216 zero-shift columns `72 / 72 / 72` and ran one shifted task per card (**2.10×** speedup); adding a 4th GPU cannot parallelize past 3 shifted tasks.
- Parity across 43 calls vs 1 GPU at the same sampling: `max |ΔE| = 1.85e-11 Ha`, `max |Δσ_iso| = 0.000297 ppm`, `max |Δσ_tensor| = 0.000452 ppm` (CG residual `6.04e-8`, eigenstate residual `9.49e-9`). Note that $\Gamma$ sampling is a scaling test, not a substitute for k-point convergence.

**Shared GIPAW host reconstruction tables (`PLAN.md` §15.5):** All ranks share a single species reconstruction (one angular block per $l$, one Bessel evaluation per $l$, last reconstruction cached unless `table_cache=0`), reducing host table build time on Si+O NC GIPAW files (25 Ha, `q=0.01`, CPU-only ABBA/BAAB) from `50.47 → 20.78 ms` (1 thread) and `22.95 → 5.79 ms` (4 threads) with bitwise equality (not an additional measured GPU speedup).

**Distinct-card verification on 4× A100:** `tests/test_multi_gpu.py` and `tests/test_multi_gpu_gto.py` passed `55/55` tests under NCCL, `19` selected tests with forced peer copies on distinct GPUs, and all `55` with colocated peer ranks (confirming molecular DF, COSX, and GIAO NMR parity, though no multi-GPU molecular wall-time speedup is claimed yet). Eight-GPU scaling has not been measured.

---

## AMD ROCm / HIP Backend

!!! warning "AMD hardware validation pending"
    The HIP port compiles and links with ROCm 7.2.4 for `gfx90a`, `gfx942`, and `gfx1100` with zero undefined symbols (`ldd -r`). An MI210 run reported [mixed LOBPCG rank loss](../limitations.md). Treat numerical outputs and performance as unverified until the runtime checklist in `PLAN.md` §13.5 is completed.

### Portability Architecture (`PLAN.md` §13)

LoupDFT compiles the same `.cu` and `.cpp` sources for CUDA and HIP by isolating vendor APIs to two narrow boundaries:

1. **Vendor macro header (`src/core/gpu_api.hpp` & `src/core/gpu_handles.hpp`):** Maps `gpu*` (runtime, streams, events, graphs, peer copies), `gpublas*`, and `gpufft*` macros to cudart/cuBLAS/cuFFT or to HIP runtime, hipBLAS, and hipFFT under `-DLDFT_HIP`. Opaque handle types (`GpuStream`, `GpuBlasHandle`, `GpuSolverHandle`, `GpuFftHandle`) hide differences such as cuFFT's `int` handle vs hipFFT's pointer handle.
2. **Vendor dense-solver backends (`src/numerics/dense_solver_{cuda,rocm}.cu`):** Because cuSOLVER's 64-bit generic `XsyevBatched` API has no 1-to-1 hipSOLVER equivalent, GPU LAPACK sits behind `src/numerics/dense_solver.hpp`. `dense_solver_rocm.cu` implements `{s,d}syevd_strided_batched`, `zheevd_strided_batched`, `dsyevd`, `dsyevdx`, `{d,z}potrf`, `{d,z}trtri`, `zpotrf_batched`, and `dsygvd` on rocSOLVER using a `rocblas_handle` on the `Device` stream.
3. **Wave-size portability:** The codebase uses **zero** inline PTX, `mma`/`wmma`, cuFFTDx, or cuBLASDx. All warp-level exchanges (`tools/fftgen/gen_fused_x.py`, 108-point FFT kernels, GPU random start) operate inside 32-lane groups via `shfl_xor32` and `ballot32` (`__shfl_xor(v, m, 32)` and a 64-bit ballot shifted by `__lane_id() & 32` on wave64 CDNA), making kernels independent of wave32 vs wave64 hardware width.
4. **CUDA-only features & fallbacks under HIP:**
   - **FP64 GEMM emulation & Ozaki:** `LDFT_GEMM_EMULATION` is `0` and `ozaki_enabled()` returns `false` under HIP; all FP64 GEMMs run natively (CDNA `gfx90a`/`gfx942` executes FP64 natively on matrix cores, with `gpu_fp64_ratio` returning `1` for `gfx90a`, `2` for `gfx908`/`gfx94x`/`gfx95x`, `16` for RDNA2, and `32` for RDNA3/4).
   - **108×108 LDS plane FFT (`LDFT_FFT108_COOP=3`):** Requires 93 KiB dynamic shared memory per block; on 64 KiB LDS MI200/MI300 GPUs the existing `gpuDevAttrMaxSharedMemoryPerBlockOptin` check automatically falls back to hipFFT.
   - **HIP launch bounds (`LDFT_HIP_BOUNDS(n)`):** Supplies explicit `__launch_bounds__(n)` on fixed-block-size kernels (`parallel_for` 256, reductions 128, `cooperative108` 128, `block108` 288) under HIP so HIP-Clang does not default to 1024-thread blocks (which caps CDNA at 128 VGPRs/lane).

### Building & Loading the HIP Library

Requires ROCm 7.2+ (`hipcc`, `hip-dev`, `rocm-llvm`, `hipblas-dev`, `hipfft-dev`, `rocsolver-dev`, `rocblas-dev`):

```bash
# Default fat library: gfx90a (MI200) + gfx942 (MI300) + gfx1100 (RDNA3)
tools/build_hip.sh

# Single target (e.g., MI300)
HIP_ARCH=gfx942 tools/build_hip.sh
```

The library is written to `${LOUPDFT_BUILD:-$HOME/build/loupdft}/<targets-joined-by-hyphen>/libloupdft.so` (e.g., `~/build/loupdft/gfx90a-gfx942-gfx1100/libloupdft.so`, ~50 MB fat binary). Load it from Python via `LOUPDFT_ARCH=gfx90a-gfx942-gfx1100` or `LOUPDFT_LIB=/path/to/libloupdft.so`.

### Offline Register Census (ROCm 7.2.4, `PLAN.md` §§13.4, 13.6, 14)

Static resource analysis via `hipcc -Rpass-analysis=kernel-resource-usage` (with `LDFT_HIP_BOUNDS` enabled):

| Target | `fused_x` kernels spilling | Max `fused_x` scratch (B/lane) | `xc_grid` spilling | Crystal GIPAW NMR | GTO 3c / Grid AO |
| --- | --- | ---: | --- | --- | --- |
| `gfx90a` (MI200, wave64) | 98 / 318 | 3,840 | 0 / 11 | 0 / 44 ($\le 46$ VGPRs) | 3c: 0 scratch (255–256 VGPRs) |
| `gfx942` (MI300, wave64) | 103 / 318 | 3,740 | 0 / 11 | 0 / 44 ($\le 46$ VGPRs) | Grid AO: 912 B/lane |
| `gfx1100` (RDNA3, wave32) | 205 / 318 | 4,724 | 5 / 11 | 0 / 44 ($\le 46$ VGPRs) | — |

LOBPCG and wavefunction FFT kernels do not spill; the remaining `fused_x` spills are long complex-double 1D register x-transforms (up to 108 points per thread).

### Pending AMD Hardware Verification Checklist (`PLAN.md` §13.5)

Before relying on ROCm builds in production, an AMD GPU node (MI210/MI250X/MI300A/MI300X or RDNA3) must verify:

1. **Full pytest suite parity** against CUDA and Quantum ESPRESSO references (with `LOUPDFT_LIB` pointing to the HIP build; `test_gemm_emulation.py` needs a HIP skip because cuBLAS emulation is CUDA-only).
2. **Wave64 32-lane primitives:** `tests/test_fused_k.py` and `tests/test_random_start.py` on `gfx90a`/`gfx942` (wave64) and `gfx1100` (wave32), including half-empty last wavefronts in 288- and 448-thread blocks.
3. **rocSOLVER behavior:** Eigenvector layout and accuracy of `dsyevdx` / batched `syevd` vs cuSOLVER on LOBPCG Rayleigh-Ritz matrices, 32-bit `rocblas_int` info arrays, and rocBLAS handle workspace pool growth outside the LoupDFT arena.
4. **hipFFT / rocFFT plans:** User work areas with auto-allocation disabled, strided x-line pruned plans, and first-use JIT plan compilation latency.
5. **HIP Graphs & performance tuning:** Capture behavior in `Hamiltonian::apply_graph` (falls back to normal launches if capture fails), FP64 `atomicAdd` CAS-loop cost on `gfx90a`, and lane-split tuning for spilling `fused_x` lengths.
6. **Multi-GPU RCCL:** Distinct-card `librccl.so.1` collectives across multiple AMD GPUs.

---

## See Also

- [Performance Benchmarks](../benchmarks.md) — full single- and multi-GPU timing tables
- [Oracle Verification](../verification.md) — parity gates and multi-GPU test coverage
- [Install & Build](../install.md) — CUDA and ROCm/HIP build prerequisites
- [Limitations & Roadmap](../limitations.md) — MPI, placement, and hardware scope
- [Environment Variables](../reference/environment.md) — `LOUPDFT_NCCL`, `LOUPDFT_GTO_GPUS`, `LOUPDFT_ARCH`, `LOUPDFT_LIB`
