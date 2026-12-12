# Environment Variables

Complete reference of every environment variable read by `libloupdft.so` (`src/`), the Python package (`loupdft/`), the test suite (`tests/`), and the build scripts (`Makefile`, `tools/`). Defaults and semantics are verified directly against source.

!!! note "Plane-wave solver & mixing options"
    Plane-wave SCF controls (such as `eigensolver`, `precision`, `fp32_until`, `mix_alpha`, `mix_kerker_q0`, `mix_ldos`, `mix_diel_eps`, `mix_fcc_repeats`, `gemm_emulation`, and `restart_xl*`) are passed as named keyword arguments to `System(...)` / `System.scf(...)` (or `ldft_system_set_*` in C), **not** as environment variables. See [Eigensolvers & SCF Mixing](../guide/solvers-and-mixing.md) and [C ABI Headers](c-api.md).

---

## Library Loading, Host LAPACK & Device Pool

| Variable | Default | Source | Behavior |
| --- | --- | --- | --- |
| `LOUPDFT_LIB` | unset | `loupdft/_lib.py`, `tools/gpu.sh` | Explicit full path to `libloupdft.so`. Overrides `LOUPDFT_ARCH`. |
| `LOUPDFT_ARCH` | `"sm_120"` | `loupdft/_lib.py` | Build architecture subdirectory under `~/build/loupdft/<arch>/libloupdft.so` when `LOUPDFT_LIB` is unset (e.g., `sm_89`, `sm_80`, or `gfx90a-gfx942-gfx1100` for HIP). |
| `LOUPDFT_LAPACK` | unset (auto) | `src/numerics/host_lapack.cpp`, `loupdft/_lib.py` | Path to a shared LAPACK library (`dsyevd`/`zheevd`/`potrf`/`trtri`, LP64 or ILP64 `_64_`) used for small dense solves. When unset, Python locates SciPy/NumPy's bundled OpenBLAS; `"none"` keeps all solves on the GPU. |
| `LOUPDFT_DEVICE_POOL` | `"1"` (on) | `src/core/device.cu` | Keeps up to 8 freed `Device` contexts ($\le 1/8$ GPU VRAM, with cached FFT plans) for reuse across `System` calls. Set `"0"` to destroy devices immediately on `System.close()`. |
| `LOUPDFT_ARENA_CHECK` | unset / `"0"` | `src/core/arena.cu`, `tools/sanitize.sh` | Any non-empty value other than `"0"` switches `Arena` to checked mode (one `gpuMalloc` per buffer) so `compute-sanitizer` can detect out-of-bounds accesses across allocations. |
| `OMP_NUM_THREADS` | CPU count | `loupdft/gto.py` | Caps concurrent host worker count assumed when budgeting LDF host domain-inversion scratch. (`loupdft/qe.py` explicitly forces `OMP_NUM_THREADS=1` for `pw.x` subprocesses.) |

---

## FFT & Plane-Wave Kernels

| Variable | Default | Source | Behavior |
| --- | --- | --- | --- |
| `LDFT_FFT108_COOP` | unset / `"0"` | `src/operators/fused_x.cu` | Controls specialized 108-point FFT kernels on $108^3$ grids: `0` = standard generated/library path; `1` = cooperative 108-point x-transform (`launch108`); `2` = cooperative local 108-point x-transform (`block108` for FP64, `launch108` for FP32); `3` = `2` plus the 93 KiB shared-memory FP32 $108 \times 108$ y-z plane transform (`plane108`) where device opt-in shared memory supports it (falls back automatically on 64 KiB LDS AMD CDNA GPUs). |

---

## Precision, Ozaki Emulation & Profiling

| Variable | Default | Source | Behavior |
| --- | --- | --- | --- |
| `LOUPDFT_OZAKI` | auto (`-1`) | `src/numerics/ozaki.cu` | Controls LoupDFT's INT8 tensor-core Ozaki-I FP64 GEMM path (`gemm_f64`, used in molecular GTO/TenXC for $mnk \ge 2^{24}$). Auto enables it on CUDA GPUs with `fp64_ratio >= 16` (e.g., RTX Ada/Ampere/Blackwell). Set `"1"` to force on, `"0"` to force native DGEMM. Always disabled under ROCm/HIP. |
| `LOUPDFT_OZAKI_SLICES` | `8` | `src/numerics/ozaki.cu` | Number of signed 7-bit INT8 slices (`2..9`) used by `gemm_f64` when Ozaki is enabled. Eight slices preserve 56 bits relative to row/column maxima. |
| `LOUPDFT_OZAKI_DEBUG` | unset (off) | `src/numerics/ozaki.cu` | When set, prints diagnostics to `stderr` whenever `cublasGemmEx` refuses an INT8 shape and falls back to native DGEMM. |
| `LOUPDFT_GTO_GEMM_EMU` | unset (off) | `src/api/gto_api.cu`, `src/operators/gto_mgpu.cu` | Configures cuBLAS FP64 fixed-point emulation on `ldft_gto` devices via `"mode,bits"` (parsed with `%d,%d`, e.g. `"2,40"`). Disallowed in multi-rank TenXC `ldft_gto_rpa_on`. |
| `LOUPDFT_GTO_GPU_EIGH` | `"1"` (on) | `loupdft/gto_scf.py`, `loupdft/tenxc.py` | Dispatches generalized Fock diagonalization (`eigh`) to the GPU (`ldft_gto_eigh`) for `nao >= 200`. Set `"0"` to use SciPy on the CPU. |
| `LOUPDFT_GTO_PROFILE` | unset / `"0"` | `src/core/phase_timer.hpp`, `loupdft/gto.py`, `loupdft/gto_mgpu.py` | Non-zero prints per-phase synchronized GPU wall times and GTO placement / split-`B` summaries to `stdout`/`stderr`. |

---

## Molecular GTO Fitting, Placement & Exchange

Setting any explicit placement override (`LOUPDFT_GTO_HOST_B`, `LOUPDFT_GTO_HOST_WORK`, `LOUPDFT_GTO_DIRECT`, `LOUPDFT_GTO_B_DEVICE_GIB`) or low-level screening/chunk override disables automatic memory-rescue selection in `NativeRKS` (`PLAN.md` §14).

| Variable | Default | Source | Behavior |
| --- | --- | --- | --- |
| `LOUPDFT_GTO_FIT` | `"auto"` (`NativeRKS`) / `"dense"` (`DensityFit`) | `loupdft/gto_scf.py`, `loupdft/gto.py` | Density-fitting method when `fit_method=None`: `"auto"`, `"dense"`, or `"local"` (sparse LDF). Keyword arguments take precedence. |
| `LOUPDFT_GTO_K` | `"auto"` | `loupdft/gto_scf.py` | Exact-exchange method when `k_method=None`: `"auto"`, `"df"`, or `"cosx"`. Keyword arguments take precedence. |
| `LOUPDFT_GTO_LOCAL_K` | unset (off) | `loupdft/gto_scf.py` | Float completeness threshold (e.g. `1e-6`) enabling opt-in Cholesky-localized occupied-orbital exchange (`k_local`). Requires single-GPU dense DF. |
| `LOUPDFT_GTO_CHOLESKY_W` | `"1"` (on) | `loupdft/gto.py` | Uses lower-triangular Cholesky inverse $W = L^{-1}$ when the auxiliary metric is well-conditioned (halving `fit_W` FLOPs). Set `"0"` to force symmetric $M^{-1/2}$ eigendecomposition. |
| `LOUPDFT_GTO_HOST_B` | `"auto"` | `loupdft/gto.py` | Placement of packed dense $B$: `"auto"`, `"0"` (force all on device), or `"1"` (force pinned host memory). |
| `LOUPDFT_GTO_HOST_WORK` | `"auto"` | `loupdft/gto.py` | Placement of work caches (`BY` in `exchange_right`, `BC'` in GIAO): `"auto"`, `"0"` (device), or `"1"` (pinned host). |
| `LOUPDFT_GTO_DIRECT` | `"auto"` | `loupdft/gto.py` | Direct 3-center recomputation (no stored $B$): `"auto"`, `"0"` (store $B$), or `"1"` (force direct). |
| `LOUPDFT_GTO_B_DEVICE_GIB` | unset | `loupdft/gto.py` | Upper cap (GiB) on device-resident auxiliary columns of $B$ in split host/device mode. Conflicts with `LOUPDFT_GTO_HOST_B=0` if smaller than full $B$. |
| `LOUPDFT_GTO_UNPACK_MB` | `"1024"` | `src/operators/gto_df.cu`, `gto_mgpu.cu`, `loupdft/gto.py`, `gto_mgpu.py` | Unpack block budget (MiB) for packed-triangle $B$ contractions. |
| `LOUPDFT_GTO_STAGE` | `"1"` (on) | `src/operators/gto_df.cu`, `loupdft/gto.py` | Enables two-slot asynchronous copy staging for host-pinned $B$ columns. Set `"0"` to let the GPU read pinned host memory directly. |
| `LOUPDFT_GTO_B32CACHE` | `"1"` (on) | `src/operators/gto_df.cu`, `gto_ldf.cu`, `gto_mgpu.cu` | Caches FP32 copies of $B$ (or LDF $C$) in spare VRAM for FP32 exchange passes. Set `"0"` to disable. |
| `LOUPDFT_GTO_AOCACHE` | `"1"` (on) | `src/operators/gto_grid.cu` | Caches evaluated XC grid AO values in spare VRAM outside the arena. Set `"0"` to disable. |
| `LOUPDFT_GTO_AOCACHE_GIB` | unset (all spare VRAM minus reserve) | `src/operators/gto_grid.cu` | Caps GPU VRAM (GiB) available to the XC AO cache. |
| `LOUPDFT_GTO_BLOCK` | `"0"` (auto) | `loupdft/gto.py` | Number of XC quadrature points per GPU chunk when `block=0` is passed to `DensityFit.set_grid`. |
| `LOUPDFT_GTO_LDF_RDOM` | `"1.8"` | `loupdft/gto.py` | Local density-fitting pair-domain radius in Å when `ldf_rdom=None`. |
| `LOUPDFT_GTO_LDF_PCUT` | `"1e-10"` | `loupdft/gto.py` | Local density-fitting Schwarz pair screening threshold when `ldf_pcut=None`. |
| `LOUPDFT_GTO_RAW_CMAX` | unset (auto, up to 4096 / 2048 mgpu) | `src/operators/gto_df.cu`, `gto_mgpu.cu` | Caps the raw auxiliary shell batch size (primarily for multi-chunk testing on small molecules). |
| `LOUPDFT_GTO_OCHUNK` | unset (auto) | `src/operators/gto_df.cu`, `gto_df_grad.cu` | Caps the occupied-orbital chunk size in GIAO/gradient/direct passes (primarily for tests). |

---

## Seminumerical Exchange (COSX) & Molecular GIAO NMR

| Variable | Default | Source | Behavior |
| --- | --- | --- | --- |
| `LOUPDFT_GTO_COSX_GRID` | unset (`1` explicit / `"tuned"` auto) | `loupdft/gto_scf.py` | Selects COSX grid when `cosx_grid_level=None`: `"tuned"` (pruned `(20,50)` H / `(25,194)` heavy) or an integer PySCF grid level (e.g., `0`, `1`). |
| `LOUPDFT_COSX_THR` | `1e-11` | `src/operators/gto_snk.{hpp,cu}` | Chunk/pair numerical screening threshold for `GtoSnK`. |
| `LOUPDFT_COSX_HYBRID_THR` | `1e-4` | `src/operators/gto_snk.{hpp,cu}` | Pair-bound split between FP64 and FP32 evaluation in FP64 COSX mode (`0` disables hybrid split). |
| `LOUPDFT_COSX_BLOCK` | `"0"` (auto) | `src/operators/gto_snk.cu`, `loupdft/gto.py` | Number of COSX grid points per GPU chunk. |
| `LOUPDFT_COSX_AOCACHE` | `"1"` (on) | `src/operators/gto_snk.cu` | Caches FP64 and FP32 value-only COSX AO blocks in spare VRAM. Set `"0"` to disable. |
| `LOUPDFT_NMR_TOL` | `1e-7` | `loupdft/molecular_nmr.py` | Default CPHF conjugate-gradient convergence tolerance when `tol=None` in `giao_shielding()`. |
| `LOUPDFT_CPHF_F32` | `"1"` (on) | `loupdft/molecular_nmr.py` | Runs native CPHF exchange products in FP32 with FP64 iterative refinement (~`1e-5 ppm` shift). Set `"0"` to evaluate RHS $K$ and the first residual in FP64. |
| `LOUPDFT_GIAO_F32` | `"1"` (on) | `src/operators/gto_df.cu`, `gto_ldf.cu`, `gto_mgpu.cu` | Contracts GIAO $g_P C_o$ and $K^{(1)}$ products in FP32 (`kGiaoF32Default = true`; ~`3e-5 ppm` on caffeine). Set `"0"` for FP64. |
| `LOUPDFT_GIAO_SKIP_ONE_CENTER` | `"1"` (on) | `src/operators/gto_df.cu`, `gto_ldf.cu`, `gto_mgpu.cu` | Skips vanishing one-center shell pairs in `giao_jk`. Set `"0"` to evaluate them explicitly (for diagnostic checks). |

---

## Multi-GPU, Build & Test Suite

| Variable | Default | Source | Behavior |
| --- | --- | --- | --- |
| `LOUPDFT_NCCL` | unset (auto) | `src/core/comm.cu` | Multi-GPU device collective selector: unset uses NCCL/RCCL whenever all ranks have distinct GPUs and the library loads, else peer copies; `"0"` forces peer copies; `"1"` strictly requires distinct GPUs and a loadable NCCL/RCCL library. |
| `LOUPDFT_GTO_GPUS` | `""` | `loupdft/gto_mgpu.py` | Default multi-GPU specification (integer count or comma-separated ordinals) read when `gpus=None` in molecular GTO constructors. Ignored if `gpus=[]` is passed explicitly. |
| `LOUPDFT_TEST_GPUS2`, `LOUPDFT_TEST_GPUS3` | `"0,0"`, `"0,0,0"` | `tests/test_multi_gpu*.py`, `tests/test_tenxc_v3.py` | Comma-separated GPU ordinals used by 2-rank and 3-rank multi-GPU tests (e.g., set `"0,1"` / `"0,1,2"` on multi-GPU nodes). |
| `LDFT_TEST_ARENA_MB` | `768` | `src/api/guard.cu` | Arena size (MiB) of the lazily initialized singleton device backing standalone `ldft_test_*` C test hooks. |
| `LOUPDFT_PSEUDO_DIR` | `~/loupdft_pseudo` | `tests/util.py`, `tools/collect_pseudos.sh` | Directory containing UPF pseudopotential files used by tests. |
| `LOUPDFT_QE_VERSION` | `"7.6"` | `loupdft/qe.py` | Expected Quantum ESPRESSO version checked against `pw.x` output and embedded in QE cache keys (`"7.5"` serves legacy 7.5 cache entries). |
| `LOUPDFT_PW` | `~/qe-<ver>/source/bin/pw.x` | `loupdft/qe.py` | Explicit path to Quantum ESPRESSO `pw.x` for oracle tests. |
| `LOUPDFT_QE_CACHE` | `tests/_qe_cache` | `loupdft/qe.py` | Directory storing cached JSON outputs from `pw.x` oracle runs. |
| `LOUPDFT_QE_CACHE_ONLY` | unset (off) | `loupdft/qe.py`, `tools/ws_test.sh` | Non-empty serves QE oracle results strictly from `LOUPDFT_QE_CACHE` without requiring `pw.x` installed (fails loudly on cache miss). |
| `CUDA_ARCH` | `"sm_120"` | `Makefile`, `tools/build.sh`, `tools/gpu.sh` | Target NVIDIA SM architecture (e.g., `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_120`). |
| `HIP_ARCH` | `"gfx90a,gfx942,gfx1100"` | `Makefile`, `tools/build_hip.sh` | Comma-separated AMD GPU offload targets for `GPU=hip` builds. |
| `ROCM_PATH` | `"/opt/rocm"` | `Makefile`, `tools/build_hip.sh` | ROCm toolchain prefix used to locate `hipcc`, headers, and libraries. |
| `LOUPDFT_BUILD` | `~/build/loupdft` | `tools/build.sh`, `tools/build_hip.sh` | Root output directory for object files and `libloupdft.so`. |
| `JOBS`, `LOUPDFT_PY`, `COMPUTE_SANITIZER` | `12`, `~/environments/loupdft/bin/python`, `/usr/local/cuda/bin/compute-sanitizer` | `tools/build*.sh`, `tools/t.sh`, `tools/sanitize.sh` | Parallel build job count, Python interpreter path for test wrappers, and CUDA Compute Sanitizer binary path. |
