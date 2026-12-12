# Install & Build

LoupDFT is built from source as a shared C++20/CUDA (or ROCm/HIP) library (`libloupdft.so`) loaded by the `loupdft` Python package via `ctypes`. There is no PyPI wheel yet; you compile `libloupdft.so` for your target GPU architecture and point Python at the repository checkout.

## Requirements

- **Operating system:** Linux x86_64 or WSL2 on Windows. Native Windows and macOS are not supported.
- **Compiler:** A C++20 host compiler (`g++`) with OpenMP (`-fopenmp`).
- **GPU toolchain:**
    - **NVIDIA CUDA:** CUDA Toolkit 12.x or newer (`nvcc`, `libcufft`, `libcublas`, `libcublasLt`, `libcusolver`, `libcudart`). CUDA 13 is required for cuBLAS fixed-point FP64 emulation (`gemm_emulation`).
    - **AMD ROCm (compile-verified only):** ROCm 7.2 or newer (`hipcc`, `hipfft`, `hipblas`, `rocsolver`, `rocblas`, `amdhip64`). See [AMD ROCm / HIP build](#amd-rocm-hip-build) below.
- **Python 3.12** with dependencies matching the features you use:

| Scope | Python packages |
| --- | --- |
| Core plane-wave engine (`loupdft.system`) | `numpy` |
| Host LAPACK offload & TenXC quadrature | `scipy` |
| ASE calculator & geometry optimization | `ase` |
| D3(BJ) dispersion (`d3=True`, `loupdft.dispersion`) | `dftd3` (`simple-dftd3`) |
| Molecular GTO (`NativeRKS`), GIAO NMR, `TenXC`, Libxc tests | `pyscf` (plus `basis_set_exchange` for basis sets outside PySCF such as `pcSseg-2`) |
| Test suite & code generators (`tools/xcgen`) | `pytest`, `spglib`, `sympy` |

## Build for NVIDIA CUDA

Clone the repository and compile `libloupdft.so` for your GPU compute capability using `tools/build.sh` (or `make` directly):

```bash
git clone https://github.com/FZWINGEL-UBT/LoupDFT.git
cd LoupDFT

tools/build.sh                     # default: sm_120 -> ~/build/loupdft/sm_120/libloupdft.so
CUDA_ARCH=sm_89 tools/build.sh     # RTX 40 / Ada Lovelace
CUDA_ARCH=sm_86 tools/build.sh     # RTX A4000 / Ampere workstation
CUDA_ARCH=sm_80 tools/build.sh     # A100
```

`tools/build.sh` wraps the `Makefile` with `PATH=/usr/local/cuda/bin:$PATH`, `JOBS=12`, and `LOUPDFT_BUILD=$HOME/build/loupdft`. Objects and the final shared library are placed under `$(BUILD)/$(CUDA_ARCH)/` so builds for different architectures never share object files and nothing is written into the source tree.

### `Makefile` variables

| Variable | Default (`Makefile` / `tools/build.sh`) | Purpose |
| --- | --- | --- |
| `GPU` | `cuda` | Backend: `cuda` or `hip` |
| `CUDA_ARCH` | `sm_120` | Target NVIDIA compute capability (`sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_120`, …) |
| `BUILD` / `LOUPDFT_BUILD` | `build` / `$HOME/build/loupdft` | Root directory for per-arch object and library output |
| `CUDA_HOME` | `/usr/local/cuda` | CUDA toolkit root (`CUDA_INC`, `CUDA_LIB`, `NVCC` derive from it) |
| `CXX` | `g++` | C++20 host compiler |
| `OPT` | `-O3` | Optimization level |
| `JOBS` | `12` (`tools/build.sh`) | Parallel `make -j` jobs |

If CUDA headers and libraries live in a non-standard prefix (such as a conda toolchain), override `CUDA_INC`, `CUDA_LIB`, and `NVCC` explicitly:

```bash
make -j8 BUILD="$HOME/build/loupdft" CUDA_ARCH=sm_89 \
    CUDA_INC=/path/to/include CUDA_LIB=/path/to/lib64 NVCC=/path/to/nvcc
```

The CUDA build passes `-Werror cross-execution-space-call` to `nvcc` so any accidental host-only math call inside device code fails compilation rather than returning silent garbage at runtime.

## AMD ROCm / HIP build

!!! warning "Compile-verified only — not yet tested on AMD hardware"
    The HIP backend compiles and links cleanly under ROCm 7.2+ with zero undefined symbols, but **it has never been executed on an AMD GPU**. Its numerical results and runtime behavior are unverified until hardware validation completes; see [Multi-GPU & ROCm/HIP](guide/multi-gpu-and-rocm.md) and [Limitations & Roadmap](limitations.md).

The same `src/` tree builds for AMD GPUs via `tools/build_hip.sh` (which invokes `make GPU=hip`):

```bash
tools/build_hip.sh                     # fat library: gfx90a,gfx942,gfx1100
HIP_ARCH=gfx942 tools/build_hip.sh     # single target (MI300)
```

`ROCM_PATH` defaults to `/opt/rocm`. Output goes to `$LOUPDFT_BUILD/<targets joined by '-'>/libloupdft.so` (for example, `~/build/loupdft/gfx90a-gfx942-gfx1100/libloupdft.so`). Point Python at it with either `LOUPDFT_ARCH=gfx90a-gfx942-gfx1100` or `LOUPDFT_LIB=/path/to/libloupdft.so`.

## Python path and library discovery

Add the repository root to `PYTHONPATH` (or run Python from the repository root) and configure `libloupdft.so` lookup:

```bash
export PYTHONPATH=/path/to/LoupDFT:$PYTHONPATH
export LOUPDFT_LIB="$HOME/build/loupdft/sm_89/libloupdft.so"
```

When `loupdft` loads the shared library (`loupdft/_lib.py`), it resolves the path in this order:

1. `LOUPDFT_LIB`, if set in the environment.
2. `~/build/loupdft/<LOUPDFT_ARCH>/libloupdft.so`, where `LOUPDFT_ARCH` defaults to `sm_120`.

### Host LAPACK auto-discovery

Small dense eigenproblems and Cholesky factorizations (a few dozen rows) are faster on the CPU than launching GPU cuSOLVER/rocSOLVER kernels. On import, `loupdft._lib` automatically checks for the OpenBLAS shared library shipped inside the installed `scipy` or `numpy` wheel (`libscipy_openblas-*.so*` / `libscipy_openblas64_*.so*`) and registers it with `ldft_set_host_lapack` unless `LOUPDFT_LAPACK` is set. Set `LOUPDFT_LAPACK=none` (or call `loupdft._lib.set_host_lapack("none")`) to force every dense solve onto the GPU. See [Environment Variables](reference/environment.md) for all runtime controls.

## Pseudopotentials

Plane-wave calculations read standard **UPF v2** pseudopotential files:

- **Norm-conserving (NC):** e.g. PseudoDojo ONCVPSP v0.4/v0.5 or SG15 v1.2 (with or without non-linear core corrections).
- **Ultrasoft (US):** RRKJUS UPF datasets.
- **PAW:** e.g. JTH v1.1 PAW datasets in UPF format (GPAW PAW-XML is not read directly).
- **GIPAW NMR:** NC, US, or PAW (`paw_as_gipaw`) UPF v2 files carrying GIPAW reconstruction data (`PP_GIPAW_*`).

Pass UPF paths directly to `System(species=[...])` or `LoupDFT(pseudopotentials={"Si": "/path/to/Si.upf"})`.

For running the repository's test suite, set `LOUPDFT_PSEUDO_DIR` (default `~/loupdft_pseudo`) to the directory holding the test UPF files. The helper script `tools/collect_pseudos.sh` illustrates the exact filenames expected by `tests/` and copies them from local Quantum ESPRESSO, PseudoDojo, JTH, and QE-GIPAW directories without downloading anything.

## Verify the installation

Check that Python finds the compiled library, prints its version, and sees the expected host LAPACK path:

```bash
python3 -c '
import loupdft
from loupdft._lib import lib_path, host_lapack
print("library:", lib_path())
print("version:", loupdft.version())
print("host LAPACK:", host_lapack() or "(none; GPU-only)")
'
```

To run the full or targeted test suite on a GPU host, see [Development](development.md).

Next: [Quickstart](quickstart.md).
