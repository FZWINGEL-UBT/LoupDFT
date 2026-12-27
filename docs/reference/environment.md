# Environment Variables

Complete reference of every environment variable read by `libloupdft.so` (`src/`), the Python package (`loupdft/`), the test suite (`tests/`), and the build/benchmark scripts (`Makefile`, `tools/`). Defaults and semantics are verified directly against source.

!!! note "Plane-wave solver & mixing options"
    Plane-wave SCF controls (such as `eigensolver`, `precision`, `fp32_until`, `mix_alpha`, `mix_kerker_q0`, `mix_ldos`, `mix_diel_eps`, `mix_fcc_repeats`, `gemm_emulation`, `dipole_correction`, `coulomb_truncation`, `nmr_eig`, and `restart_xl*`) are passed as named keyword arguments to `System(...)` / `System.scf(...)` (or `ldft_system_set_*` in C), **not** as environment variables. See [Eigensolvers & SCF Mixing](../guide/solvers-and-mixing.md) and [C ABI Headers](c-api.md).

---

## Library Loading, Host LAPACK & Device Pool

| Variable | Default | Source | Behavior |
| --- | --- | --- | --- |
| `LOUPDFT_LIB` | unset | `loupdft/_lib.py`, `tools/gpu.sh`, `tools/package_rocm_nmr.sh` | Explicit full path to `libloupdft.so`. Overrides `LOUPDFT_ARCH`. |
| `LOUPDFT_ARCH` | `"sm_120"` | `loupdft/_lib.py` | Build architecture subdirectory under `~/build/loupdft/<arch>/libloupdft.so` when `LOUPDFT_LIB` is unset (e.g., `sm_89`, `sm_80`, or `gfx90a-gfx942-gfx1100` for HIP). |
| `LOUPDFT_LAPACK` | unset (auto) | `src/numerics/host_lapack.cpp`, `loupdft/_lib.py` | Path to a shared LAPACK library (`dsyevd`/`zheevd`/`potrf`/`trtri`, LP64 or ILP64 `_64_`) used for small dense solves. When unset, Python locates SciPy/NumPy's bundled OpenBLAS; `"none"` keeps all solves on the GPU. |
| `LOUPDFT_DEVICE_POOL` | `"1"` (on) | `src/core/device.cu` | Keeps up to 8 freed `Device` contexts ($\le 1/8$ GPU VRAM, with cached FFT plans) for reuse across `System` calls. Set `"0"` to destroy devices immediately on `System.close()`. |
| `LOUPDFT_ARENA_CHECK` | unset / `"0"` | `src/core/arena.cu`, `tools/sanitize.sh` | Any non-empty value other than `"0"` switches `Arena` to checked mode (one `gpuMalloc` per buffer) so `compute-sanitizer` can detect out-of-bounds accesses across allocations. |
| `OMP_NUM_THREADS` | CPU count | `loupdft/gto.py` | Caps concurrent host worker count assumed when budgeting LDF host domain-inversion scratch. (`loupdft/qe.py` explicitly forces `OMP_NUM_THREADS=1` for `pw.x` subprocesses.) |

---

## Plane-Wave FFT & Periodic TenXC Kernels

| Variable | Default | Source | Behavior |
| --- | --- | --- | --- |
| `LDFT_FFT108_COOP` | unset / `"0"` | `src/operators/fused_x.cu` | Controls specialized 108-point FFT kernels on $108^3$ grids: `0` = standard generated/library path; `1` = cooperative 108-point x-transform (`launch108`); `2` = cooperative local 108-point x-transform (`block108` for FP64, `launch108` for FP32); `3` = `2` plus the 93 KiB shared-memory FP32 $108 \times 108$ y-z plane transform (`plane108`) where device opt-in shared memory supports it (falls back automatically on 64 KiB LDS AMD CDNA GPUs). |
| `LOUPDFT_TENXC_LR_TENSOR` | `"1"` (on) | `src/api/periodic_tenxc_v4.cu` | Enables the exact G-space Parseval long-range band-exchange tensor (`LrBandExchange`, zero 3D FFTs per GKS/DDH iteration for $\omega > 0$). Set `"0"` to fall back to FFT-based `add_exchange_occ` for A/B testing. |
| `LOUPDFT_TENXC_GSPACE_VEL` | `"1"` (on) | `src/derived/periodic_rpa_gspace.cu` | Evaluates the periodic LR exact-exchange velocity commutator $i[K_{\text{LR}}, \mathbf{r}] = \partial K_{\text{LR}}/\partial\mathbf{k}$ via G-space Parseval GEMMs and GPU 3D Miller LUTs (zero 3D FFTs). Set `"0"` for the FFT fallback. |
| `LOUPDFT_TENXC_GSPACE_RPA` | `"1"` (on) | `src/derived/periodic_rpa_gspace.cu` | Builds periodic G-space LR-dRPA transition tiles directly via plane-wave gather + batched c32/c64 GEMMs (zero 3D FFTs, whenever `!real_gamma` or `d_gamma_pos` is available). Set `"0"` to fall back to real-space orbital FFT caching. |
| `LOUPDFT_TENXC_THC` | `"auto"` | `loupdft/tenxc.py`, `loupdft/tenxc_v7.py` | Controls molecular AO-LS-THC $O(N^3)/O(N^4)$ correlation dispatch: `"auto"` engages THC automatically at $N_{\mathrm{AO}} \ge 1000$ (`TenXCV7`) or whenever $B_{P,ia}$ exceeds free VRAM; `"0"` forces exact RI; `"1"` forces THC. |
| `LOUPDFT_TC_MODE` | auto (GPU arch) | `src/numerics/blas.cu` | Selects low-precision tensor-core GEMM mode in correlation contractions: `simt`/`0`, `tf32`/`1`, `bf16x2`/`2`, or `fp16x2`/`3`. Auto selects `bf16x2` on datacenter `sm_80`/`sm_90`/`sm_100` and ROCm/HIP, and FP32 `simt` on workstation `sm_86`/`sm_89`/`sm_120`. |

---

## Precision, Ozaki Emulation, Tensor Cores & Profiling

| Variable | Default | Source | Behavior |
| --- | --- | --- | --- |
| `LOUPDFT_OZAKI` | auto (`-1`) | `src/numerics/ozaki.cu` | Controls LoupDFT's INT8 tensor-core Ozaki-I FP64 GEMM path (`gemm_f64`, used in molecular GTO / TenXC and periodic stacked complex GEMMs for $mnk \ge 2^{24}$). Auto enables it on CUDA GPUs with `fp64_ratio >= 16` (e.g., RTX Ada/Ampere/Blackwell). Set `"1"` to force on, `"0"` to force native DGEMM. Always disabled under ROCm/HIP. |
| `LOUPDFT_OZAKI_SLICES` | `8` | `src/numerics/ozaki.cu` | Number of signed 7-bit INT8 slices (`2..9`) used by `gemm_f64` when Ozaki is enabled. Eight slices preserve 56 bits relative to row/column maxima. |
| `LOUPDFT_OZAKI_DEBUG` | unset (off) | `src/numerics/ozaki.cu` | When set, prints diagnostics to `stderr` whenever `cublasGemmEx` refuses an INT8 shape and falls back to native DGEMM. |
| `LOUPDFT_GTO_GEMM_EMU` | unset (off) | `src/api/gto_api.cu`, `src/operators/gto_mgpu.cu` | Configures cuBLAS FP64 fixed-point emulation on `ldft_gto` devices via `"mode,bits"` (parsed with `%d,%d`, e.g. `"2,40"`). Disallowed in multi-rank TenXC `ldft_gto_rpa_on`. |
| `LOUPDFT_NMR_EMU` | `"1"` (on, CUDA 13+ weak-FP64) | `src/operators/gto_df.cu`, `src/operators/gto_rpa_nmr.cu` | On CUDA 13+ builds (`LDFT_GEMM_EMULATION`) and GPUs with `fp64_ratio >= 16`, enables scoped cuBLAS `PERFORMANT` 53-bit fixed-point FP64 emulation for large correlated NMR contractions (when the device emulation mode is unset). Set `"0"` to force the column-chunked `gemm_f64` / Ozaki-I path. |
| `LOUPDFT_GTO_GPU_EIGH` | `"1"` (on) | `loupdft/gto_scf.py`, `loupdft/tenxc.py` | Dispatches generalized Fock diagonalization (`eigh`) to the GPU (`ldft_gto_eigh`) for `nao >= 200`; also required for device-resident SCF in `NativeRKS`. Set `"0"` to use SciPy on the CPU. |
| `LOUPDFT_GTO_PROFILE` | unset / `"0"` | `src/core/phase_timer.hpp`, `loupdft/gto.py`, `loupdft/gto_mgpu.py` | Non-zero prints per-phase synchronized GPU wall times and GTO placement / split-`B` summaries to `stdout`/`stderr`. |

---

## Molecular GTO Fitting, Placement, Resident SCF & Exchange

Setting any explicit placement override (`LOUPDFT_GTO_HOST_B`, `LOUPDFT_GTO_HOST_WORK`, `LOUPDFT_GTO_DIRECT`, `LOUPDFT_GTO_B_DEVICE_GIB`) or low-level screening/chunk override disables automatic memory-rescue selection in `NativeRKS` (`PLAN.md` §14).

| Variable | Default | Source | Behavior |
| --- | --- | --- | --- |
| `LOUPDFT_GTO_FIT` | `"auto"` (`NativeRKS`) / `"dense"` (`DensityFit`) | `loupdft/gto_scf.py`, `loupdft/gto.py` | Density-fitting method when `fit_method=None`: `"auto"`, `"dense"`, or `"local"` (sparse LDF). Keyword arguments take precedence. |
| `LOUPDFT_GTO_K` | `"auto"` | `loupdft/gto_scf.py` | Exact-exchange method when `k_method=None`: `"auto"`, `"df"`, or `"cosx"`. Keyword arguments take precedence. |
| `LOUPDFT_GTO_LOCAL_K` | unset (off) | `loupdft/gto_scf.py` | Float completeness threshold (e.g. `1e-6`) enabling opt-in Cholesky-localized occupied-orbital exchange (`k_local`). Requires single-GPU dense DF. |
| `LOUPDFT_GTO_RESIDENT_SCF` | `"1"` (on) | `loupdft/gto_scf.py` | Enables the resident RKS loop for stored dense DF, `nocc > 0`, `not k_local`, no neural XC hook and `LOUPDFT_GTO_GPU_EIGH != "0"`. Solvent or embedding requires `lagged_hooks=True`; host-backed fits require enough free GPU memory for SCF workspace. Set `"0"` to use the host Python loop. |
| `LOUPDFT_GTO_SCF_TF32` | auto (`nao >= 512` & fast FP64) | `src/operators/gto_scf.cu` | Uses TF32 tensor-core exchange products for the initial guess and up to 8 loose coarse-grid predictor iterations in resident hybrid DF SCF (`single` on, `grid >= 1e-2`, `single <= 1e-4`). Auto enables when `nao >= 512` and `fp64_ratio <= 4`. Set `"0"` to disable or `"1"` to force on. |
| `LOUPDFT_GTO_RECYCLE` | auto (`fp64_ratio <= 4`) | `src/operators/gto_scf.cu` | Controls guarded occupied-subspace recycling in resident SCF (active for `nao >= 256`, `5 * nocc <= nao`, no GEMM emulation): `"0"` forces full dense eigensolves; `"1"` also attempts recycling on slow-FP64 GPUs; `"2"` additionally logs recycling decisions. |
| `LOUPDFT_GTO_CHOLESKY_W` | `"1"` (on) | `loupdft/gto.py` | Uses device/host lower-triangular Cholesky inverse $W = L^{-1}$ when the auxiliary metric is well-conditioned (halving `fit_W` FLOPs). Set `"0"` to force symmetric $M^{-1/2}$ eigendecomposition. |
| `LOUPDFT_GTO_HOST_B` | `"auto"` | `loupdft/gto.py` | Placement of packed dense $B$: `"auto"`, `"0"` (force all on device), or `"1"` (force pinned host memory). |
| `LOUPDFT_GTO_HOST_WORK` | `"auto"` | `loupdft/gto.py` | Placement of work caches (`BY` in `exchange_right`, `BC'` in GIAO): `"auto"`, `"0"` (device), or `"1"` (pinned host). |
| `LOUPDFT_GTO_DIRECT` | `"auto"` | `loupdft/gto.py` | Direct 3-center recomputation (no stored $B$): `"auto"`, `"0"` (store $B$), or `"1"` (force direct). |
| `LOUPDFT_GTO_B_DEVICE_GIB` | unset | `loupdft/gto.py` | Upper cap (GiB) on device-resident auxiliary columns of $B$ in split host/device mode. Conflicts with `LOUPDFT_GTO_HOST_B=0` if smaller than full $B$. |
| `LOUPDFT_GTO_UNPACK_MB` | `"1024"` | `src/operators/gto_df.cu`, `gto_mgpu.cu`, `loupdft/gto.py`, `gto_mgpu.py` | Unpack block budget (MiB) for packed-triangle $B$ contractions. |
| `LOUPDFT_GTO_STAGE` | `"1"` (on) | `src/operators/gto_df.cu`, `loupdft/gto.py` | Enables two-slot asynchronous copy staging for host-pinned $B$ columns. Set `"0"` to let the GPU read pinned host memory directly. |
| `LOUPDFT_GTO_B32CACHE` | `"1"` (on) | `src/operators/gto_df.cu`, `gto_ldf.cu` (shared with `gto_mgpu.cu`) | Caches reclaimable FP32 copies of $B$ (or LDF $C$) in spare VRAM for FP32 exchange passes. Set `"0"` to disable. |
| `LOUPDFT_GTO_AOCACHE` | `"1"` (on) | `src/operators/gto_grid.cu` | Caches evaluated XC grid AO values in spare VRAM outside the arena. Set `"0"` to disable. |
| `LOUPDFT_GTO_AOCACHE_GIB` | unset (all spare VRAM minus reserve) | `src/operators/gto_grid.cu` | Caps GPU VRAM (GiB) available to the XC AO cache. |
| `LOUPDFT_GTO_BLOCK` | `"0"` (auto) | `loupdft/gto.py`, `loupdft/gto_scf.py` | Number of XC quadrature points per GPU chunk when `block=0` is passed to `DensityFit.set_grid`. |
| `LOUPDFT_GTO_LDF_RDOM` | `"1.8"` | `loupdft/gto.py`, `loupdft/gto_scf.py` | Local density-fitting pair-domain radius in Å when `ldf_rdom=None`. |
| `LOUPDFT_GTO_LDF_PCUT` | `"1e-10"` | `loupdft/gto.py`, `loupdft/gto_scf.py` | Local density-fitting Schwarz pair screening threshold when `ldf_pcut=None`. |
| `LOUPDFT_GTO_RAW_CMAX` | unset (auto, up to 4096 / 2048 mgpu) | `src/operators/gto_df.cu`, `gto_mgpu.cu` | Caps the raw auxiliary shell batch size (primarily for multi-chunk testing on small molecules). |
| `LOUPDFT_GTO_OCHUNK` | unset (auto) | `src/operators/gto_df.cu`, `gto_df_grad.cu` | Caps the occupied-orbital chunk size in GIAO/gradient/direct passes (primarily for tests). |

---

## Seminumerical Exchange (COSX), Molecular GIAO NMR & Correlated TenXC NMR

**TenXC v10:** use [Python options](api.md#tenxc-v10-options) for basis selection, not environment variables. Leave `LOUPDFT_GTO_GPUS` unset for a single current GPU. Multi-GPU specifications are rejected. `shielding` passes `tol=1e-9` explicitly on this route, so `LOUPDFT_NMR_TOL` does not set its response threshold. Adjust the response budget on `tx.giao_shielding` separately from the SCF limit.

| Variable | Default | Source | Behavior |
| --- | --- | --- | --- |
| `LOUPDFT_GTO_COSX_GRID` | unset (`1` explicit / `"tuned"` auto) | `loupdft/gto_scf.py` | Selects COSX grid when `cosx_grid_level=None`: `"tuned"` (pruned `(20,50)` H / `(25,194)` heavy) or an integer PySCF grid level (e.g., `0`, `1`). |
| `LOUPDFT_COSX_THR` | `1e-11` | `src/operators/gto_snk.{hpp,cu}` | Chunk/pair numerical screening threshold for `GtoSnK`. |
| `LOUPDFT_COSX_HYBRID_THR` | `1e-4` | `src/operators/gto_snk.{hpp,cu}` | Pair-bound split between FP64 and FP32 evaluation in FP64 COSX mode (`0` disables hybrid split). |
| `LOUPDFT_COSX_BLOCK` | `"0"` (auto) | `src/operators/gto_snk.cu`, `loupdft/gto.py` | Number of COSX grid points per GPU chunk. |
| `LOUPDFT_COSX_AOCACHE` | `"1"` (on) | `src/operators/gto_snk.cu` | Caches FP64 and FP32 value-only COSX AO blocks in spare VRAM. Set `"0"` to disable. |
| `LOUPDFT_NMR_TOL` | `1e-7` (`molecular_nmr`) / `1e-8` (`tenxc_nmr*`) | `loupdft/molecular_nmr.py`, `tenxc_nmr.py`, `tenxc_nmr_uks.py` | Default CPHF / Z-vector conjugate-gradient convergence tolerance when `tol=None`. |
| `LOUPDFT_GTO_GPU_CPHF` | `"1"` if multi-GPU or `resident_scf`, else `"0"` | `loupdft/molecular_nmr.py` | Dispatches 3-field hybrid RKS CPHF (and fused nuclear shielding contraction when unsolvated DF) to GPU `ldft_gto_cphf*` for complete occupied-first in-core dense DF bases. Set `"0"` for host CG or `"1"` to force GPU CPHF. |
| `LOUPDFT_CPHF_F32` | Molecular NMR: `"1"` at `tol >= 1e-9`, otherwise `"0"`; `tenxc_nmr*`: `"1"`; v7/v8 magnetic solves: `"1"` at `tol >= 1e-8`, otherwise `"0"` | `loupdft/molecular_nmr.py`, `tenxc_nmr.py`, `tenxc_nmr_uks.py`, `tenxc_v7_nmr.py` | Allows FP32 exchange in CPHF/Z solves. `"0"` keeps occupied RHS $K$ and first residual in FP64 and selects full FP64 real-Z PCG for v8. Unset or `"1"` permits cached inner corrections (FP32 AO products and exchange) for dense, resident single-GPU v8 without solvent, embedding or current response, even at tighter tolerances. Each correction is checked against the original FP64 operator; stagnation restarts exact PCG. If the cache does not fit, the ordinary solve is used. |
| `LOUPDFT_CPHF_TF32` | auto (`single` & `nao >= 512`, SM $\ge 8.0$) | `src/api/gto_api.cu` | Enables TF32 tensor-core exchange predictor inside device CPHF (`ldft_gto_cphf*`, non-COSX, NVIDIA SM $\ge 8.0$), paired with FP64 residual replacement on fast-FP64 GPUs (`fp64_ratio <= 4`). Disabled under ROCm/HIP. Set `"0"` to disable or `"1"` to force on SM $\ge 8.0$. |
| `LOUPDFT_GIAO_F32` | `"1"` (on) | `src/operators/gto_df.cu`, `gto_grid.cu`, `gto_ldf.cu`, `gto_mgpu.cu` | Contracts GIAO $g_P C_o$ and $K^{(1)}$ products in FP32 (`kGiaoF32Default = true`; ~`3e-5 ppm` on caffeine) and permits TenXC v11's per-fit FP32 3-center Coulomb/GIAO integrals and `vxc_giao`/`fxc_giao` SGEMMs. Set `"0"` to force FP64. |
| `LOUPDFT_V7_NMR_F32` | `"0"` (`"1"` inside `TenXCV7.v10(..., fast=True)`) | `src/operators/gto_v7_nmr.cu`, `src/operators/gto_df.cu`, `loupdft/tenxc_v7_nmr.py` | Uses 24-bit FP32 SIMT contractions with FP64 accumulation for correlated NMR products (`v7_gemm`, `nmr_df_gemm`, `nmr_transitions`, `giao_mo_pass`, `gamma_lagrangian_nmr`), falling back to FP64 if arena memory is tight. Set `"0"` to force FP64 even in `fast=True` mode. |
| `LOUPDFT_PGG_NMR_F32` | unset (automatic) | `src/operators/gto_dyson_rpa.cu` | Uses FP32 for short magnetic PGG pair sums with FP64 accumulation when `active grid points² × occupied orbitals ≥ 400,000,000`. Set `"0"` for FP64 pair sums or `"1"` to ignore the size threshold. Forward energy and near-coincident panels stay in FP64. Requires single-GPU dense RKS iso-PGG on weak-FP64 CUDA, no current correction, at most 50 occupied orbitals, 144 AOs, 768 fitting functions, 46,080 grid points and sufficient memory. Otherwise uses the FP64 path. Explicit Ozaki, `LOUPDFT_PGG_NMR_OZ` or `LOUPDFT_GTO_GEMM_EMU` overrides take precedence. |
| `LOUPDFT_GIAO_SKIP_ONE_CENTER` | `"1"` (on) | `src/operators/gto_df.cu`, `gto_ldf.cu`, `gto_mgpu.cu` | Skips vanishing one-center shell pairs in `giao_jk`. Set `"0"` to evaluate them explicitly (for diagnostic checks). |
| `LOUPDFT_GTO_FUSE_GIAO` | unset / `"0"` (off) | `loupdft/gto.py` | Set `"1"` during distributed multi-GPU shielding preparation to retain Cartesian dipole caches from the Cholesky DF build (`ldft_gto_build_cholesky_giao` / `ldft_gto_build_cholesky_core`) for the first magnetic $J/K$ pass. |
| `LOUPDFT_GTO_CORE_GIAO` | `"1"` if `len(gpus) >= 4` & `nao >= 512`, else `"0"` | `loupdft/gto_scf.py` | Evaluates the 8 point-charge one-electron GIAO matrices ($S, H_{\text{core}}, S^{(1)}, H^{(1)}$) on GPU via `ldft_gto_core_giao` / `ldft_gto_build_cholesky_core` during NMR setup instead of CPU `libcint`. |
| `LOUPDFT_NMR_GPU_CORR` | `"1"` (on) | `loupdft/tenxc_nmr.py` | Enables native CUDA correlated GIAO-TenXC NMR kernels (`drpa_nmr_response`, `mp2_nmr_response`, `giao_k_mat`, `gamma_lagrangian_nmr`, `fxc_*`, and GPU symmetric $K[M]$). Set `"0"` to run the CPU/NumPy reference path for parity checks. |

---

## Multi-GPU, Build & Test Suite

| Variable | Default | Source | Behavior |
| --- | --- | --- | --- |
| `LOUPDFT_NCCL` | unset (auto) | `src/core/comm.cu` | Multi-GPU device collective selector: unset uses NCCL/RCCL whenever all ranks have distinct GPUs and the library loads, else peer copies; `"0"` forces peer copies; `"1"` strictly requires distinct GPUs and a loadable NCCL/RCCL library. |
| `LOUPDFT_GTO_GPUS` | `""` | `loupdft/gto_mgpu.py` | Default multi-GPU specification (integer count or comma-separated ordinals) read when `gpus=None` in molecular GTO constructors. Ignored if `gpus=[]` is passed explicitly. |
| `LOUPDFT_TEST_GPUS2`, `LOUPDFT_TEST_GPUS3`, `LOUPDFT_TEST_GPUS4` | `"0,0"`, `"0,0,0"`, `"0,0,0,0"` | `tests/test_multi_gpu*.py`, `test_tenxc_v3.py`, `test_dipole.py`, `test_coulomb_2d.py`, `tools/modal_mgpu_job.sh` | Comma-separated GPU ordinals used by 2-, 3-, and 4-rank multi-GPU tests (e.g., set `"0,1"` / `"0,1,2"` / `"0,1,2,3"` on multi-GPU nodes; `GPUS4` falls back to `GPUS3` when unset). |
| `LDFT_TEST_ARENA_MB` | `768` | `src/api/guard.cu` | Arena size (MiB) of the lazily initialized singleton device backing standalone `ldft_test_*` C test hooks. |
| `LOUPDFT_PSEUDO_DIR` | `~/loupdft_pseudo` | `tests/util.py`, `tools/collect_pseudos.sh`, `tools/bench.py`, `tools/ws_run.sh` | Directory containing UPF pseudopotential files used by tests and benchmarks. |
| `LOUPDFT_QE_VERSION` | `"7.6"` | `loupdft/qe.py` | Expected Quantum ESPRESSO version checked against `pw.x` output and embedded in QE cache keys (`"7.5"` serves legacy 7.5 cache entries). |
| `LOUPDFT_PW` | `~/qe-<ver>/source/bin/pw.x` | `loupdft/qe.py` | Explicit path to Quantum ESPRESSO `pw.x` for oracle tests (`~/wei-qe-7.5/...` when `LOUPDFT_QE_VERSION=7.5`). |
| `LOUPDFT_QE_CACHE` | `tests/_qe_cache` | `loupdft/qe.py`, `tools/ws_test.sh` | Directory storing cached JSON outputs from `pw.x` oracle runs. |
| `LOUPDFT_QE_CACHE_ONLY` | unset (off) | `loupdft/qe.py`, `tools/ws_test.sh` | Non-empty serves QE oracle results strictly from `LOUPDFT_QE_CACHE` without requiring `pw.x` installed (fails loudly on cache miss). |
| `CUDA_ARCH` | `"sm_120"` | `Makefile`, `tools/build.sh`, `tools/gpu.sh` | Target NVIDIA SM architecture (e.g., `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_120`). |
| `HIP_ARCH` | `"gfx90a,gfx942,gfx1100"` (`"gfx90a"` in `package_rocm_nmr.sh`) | `Makefile`, `tools/build_hip.sh`, `tools/package_rocm_nmr.sh` | Comma-separated AMD GPU offload targets for `GPU=hip` builds. |
| `ROCM_PATH` | `"/opt/rocm"` | `Makefile`, `tools/build_hip.sh`, `tools/package_rocm_nmr.sh` | ROCm toolchain prefix used to locate `hipcc`, headers, and libraries. |
| `LOUPDFT_BUILD` | `~/build/loupdft` | `tools/build.sh`, `tools/build_hip.sh`, `tools/modal_mgpu_pack.sh`, `tools/package_rocm_nmr.sh` | Root output directory for object files and `libloupdft.so` (`~/build/loupdft-mgpu` and `~/build/loupdft-rocm-nmr` in the packager scripts). |
| `LOUPDFT_PYENV` | Workstation-specific; see the runner scripts | `tools/ws_run.sh`, `tools/ws_test.sh`, `tools/ws_job.sh` | Set this to the Python virtual environment root on the remote workstation to override the script default. |
| `JOBS`, `LOUPDFT_PY`, `COMPUTE_SANITIZER` | `12`, `~/environments/loupdft/bin/python`, `/usr/local/cuda/bin/compute-sanitizer` | `tools/build*.sh`, `tools/t.sh`, `tools/sanitize.sh`, `tools/package_rocm_nmr.sh` | Parallel build job count, Python interpreter path for test wrappers, and CUDA Compute Sanitizer binary path. |
