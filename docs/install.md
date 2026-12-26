# Install & Build

LoupDFT is built from source as a shared C++20/CUDA (or ROCm/HIP) library (`libloupdft.so`) loaded by the `loupdft` Python package via `ctypes`. There is no PyPI wheel yet; you compile `libloupdft.so` for your target GPU architecture and point Python at the repository checkout.

## Requirements

- **Operating system:** Linux x86_64 or WSL2 on Windows. Native Windows and macOS are not supported.
- **Compiler:** A C++20 host compiler (`g++`) with OpenMP (`-fopenmp`).
- **GPU toolchain:**
    - **NVIDIA CUDA:** CUDA Toolkit 12.x or newer (`nvcc`, `libcufft`, `libcublas`, `libcublasLt`, `libcusolver`, `libcudart`). CUDA 13 is required for cuBLAS fixed-point FP64 emulation (`gemm_emulation`). For multi-GPU runs, NCCL (`libnccl.so.2` / `libnccl.so`) is discovered dynamically via `dlopen` at runtime (falling back to CUDA peer copies unless `LOUPDFT_NCCL=1`).
    - **AMD ROCm (compile-verified only):** ROCm 7.2 or newer (`hipcc`, `hipfft`, `hipblas`, `rocsolver`, `rocblas`, `amdhip64`, plus optional runtime RCCL). See [AMD ROCm / HIP build](#amd-rocm-hip-build) below.
- **Python 3.12** with dependencies matching the features you use:

| Scope | Python packages |
| --- | --- |
| Core plane-wave engine (`loupdft.system`) | `numpy` |
| Host LAPACK offload, TenXC quadrature, solvation/embedding solves | `scipy` |
| ASE calculator & molecular geometry optimization (`LoupDFT`, `NativeCalculator`) | `ase` |
| D3(BJ) dispersion (`d3=True`, `loupdft.dispersion`) | `dftd3` (`simple-dftd3`) |
| Molecular GTO (`NativeRKS`/`NativeUKS`), solvation/embedding, GIAO/pNMR, `TenXC`, Libxc tests | `pyscf` (plus `basis_set_exchange` for basis sets outside PySCF such as `pcSseg-2`, `pcSseg-3`) |
| Cross-engine QM/MACE coupling (`loupdft.qmml`, optional, lazily imported) | `loupmd` (for `MACE-POLAR-1-M/-L` polarizable embedding and Mode A/B explicit-solvent MD) |
| Test suite & code generators (`tools/xcgen`, `tools/fftgen`) | `pytest`, `spglib`, `sympy` |
| Documentation site (`tools/docs/requirements.txt`) | `mkdocs==1.6.1`, `mkdocs-material==9.8.1`, `mkdocstrings==1.0.8`, `mkdocstrings-python==2.0.11` |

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

## TenXC v11 & v10 setup { #tenxc-v10-setup }

From the cloned repository root, use an active Python 3.12 environment and **one CUDA GPU**. This standalone setup builds only for the architecture you choose. If you already built the matching library above, reuse it and set `LOUPDFT_LIB` to its actual path.

```bash
python3 -m pip install numpy scipy pyscf basis_set_exchange
arch=sm_89                     # change for your GPU
CUDA_ARCH="$arch" tools/build.sh
export LOUPDFT_LIB="${LOUPDFT_BUILD:-$HOME/build/loupdft}/$arch/libloupdft.so"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
unset LOUPDFT_GTO_GPUS
```

Use Python and the shared library from the **same checkout**. PySCF supplies the molecule and basis machinery, and Basis Set Exchange supplies the `pcSseg` sets. The native route needs neither GPU4PySCF nor pseudopotentials, an external benchmark workbook or model weights. [Run water](quickstart.md#tenxc-v10-water) in the same shell and [compare the two uniform bases](tenxc.md#run-a-calculation).

## AMD ROCm / HIP build

!!! warning "AMD hardware validation pending"
    The HIP backend compiles and links cleanly under ROCm 7.2+, and an MI210 verification bundle packager is included, but end-to-end numerical parity on AMD hardware remains unverified. See [Multi-GPU & ROCm/HIP](guide/multi-gpu-and-rocm.md) and [Limitations & Roadmap](limitations.md).

The same `src/` tree builds for AMD GPUs via `tools/build_hip.sh` (which invokes `make GPU=hip`):

```bash
tools/build_hip.sh                     # fat library: gfx90a,gfx942,gfx1100
HIP_ARCH=gfx942 tools/build_hip.sh     # single target (MI300)
```

`ROCM_PATH` defaults to `/opt/rocm`. Output goes to `$LOUPDFT_BUILD/<targets joined by '-'>/libloupdft.so` (for example, `~/build/loupdft/gfx90a-gfx942-gfx1100/libloupdft.so`). Point Python at it with either `LOUPDFT_ARCH=gfx90a-gfx942-gfx1100` or `LOUPDFT_LIB=/path/to/libloupdft.so`.

To compile, check ELF symbols (`ldd -r`), audit CDNA kernel register/scratch usage (`-Rpass-analysis=kernel-resource-usage`), and bundle a self-contained MI210 solvation/NMR verification archive (`loupdft_solv_nmr_rocm.zip` with `run_mi210_verify.py` and optional CUDA reference JSON):

```bash
tools/package_rocm_nmr.sh --arch gfx90a --out loupdft_solv_nmr_rocm.zip
# Optional: include a CUDA reference JSON and fail on any CDNA scratch/VGPR spill:
tools/package_rocm_nmr.sh --arch gfx90a --cuda-ref cuda_ref_mi210.json --strict-spill
```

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
