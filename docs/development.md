---
hide:
  - navigation
---

# Development

This page covers working on LoupDFT itself: repository layout, layer-dependency enforcement, the oracle-first testing discipline, running tests and sanitizers, regenerating generated CUDA/C++ headers, and building this documentation site. For installing and compiling the library to run calculations, see [Install & Build](install.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `src/` | C++20/CUDA/HIP engine in six strict layers: `core` (L0), `numerics` (L1), `crystal` (L2), `operators` (L3), `solvers` (L4), `derived` & `api` (L5). |
| `include/` | Public C ABI headers: `loupdft.h` (plane-wave & crystal NMR), `loupdft_gto.h` (native molecular GTO & TenXC), `loupdft_molecular.h`. |
| `loupdft/` | Python `ctypes` bindings, `System`, ASE `LoupDFT` calculator, workflows (`phonons`, `elastic`, `folding`, `concurrent`, `dispersion`), molecular GTO/NMR, and `tenxc`. |
| `loupdft/pyref/` | Independent NumPy plane-wave reference implementation used as the per-operator test oracle. |
| `tests/` | Unit, oracle, invariance, and integration tests, plus stored Libxc-QE r²SCAN references (`tests/refs/r2scan_qe/`). |
| `tools/` | Build scripts (`build.sh`, `build_hip.sh`), layer checker (`check_layers.py`), code generators (`fftgen/`, `xcgen/`), sanitizer harness (`sanitize.sh`), benchmarks (`bench.py`, `mgpu_bench.py`, `scorecard.py`), and test runners (`t.sh`, `ws_test.sh`). |
| `plans/` | Detailed technical specifications (including `plans/tenxc-v3.md`). |
| `docs/`, `mkdocs.yml` | Source files and configuration for this documentation site. |
| `Architecture.md.txt`, `PLAN.md` | Original architectural blueprint and the engineering build/verification record. |

## Layer enforcement and coding rules

Every source file under `src/` may include headers only from its own layer or lower layers ([Architecture](architecture.md)). Verify layer compliance after any header change:

```bash
make layers
# or directly:
python3 tools/check_layers.py
```

Key C++20/CUDA/HIP conventions enforced across `src/` (`PLAN.md` §3, §13):

- **Device-lambda visibility:** Any class member function containing a `[=] __device__` lambda must be `public` (`nvcc` rejects device lambdas inside `private` or `protected` methods).
- **Double arguments to device math:** Never pass integer literals to `sqrt`, `cbrt`, or `pow` in host+device code; `Makefile` compiles with `-Werror cross-execution-space-call` so host-only overloads fail at compile time.
- **Vendor isolation:** Never include CUDA or HIP vendor headers directly outside `src/core/gpu_api.hpp` or `src/numerics/dense_solver_{cuda,rocm}.cu`. Use `shfl_xor32`, `sync32`, and `ballot32` instead of raw `__shfl*_sync` or `0xffffffff` masks.
- **HIP launch bounds:** Any new fixed-block-size kernel should carry `LDFT_HIP_BOUNDS(n)` so HIP-Clang allocates registers for the actual block size rather than 1024 threads.

## Oracle-first verification philosophy

LoupDFT follows a strict bottom-up gate discipline: no higher layer builds on an operator until that operator passes its independent oracle gate ([Oracle Verification](verification.md)):

| Layer / Domain | Independent oracle |
| --- | --- |
| L0–L1 FFTs, reductions, Ewald, fields | NumPy (`loupdft/pyref`), Madelung constants, splitting invariance |
| L3 LDA, PBE, r²SCAN kernels | Libxc 7 (via PySCF) over 200,000 points per functional |
| L3–L4 `H psi`, density, $\tau$, fixed-potential eigenvalues | Explicit dense plane-wave matrices (`loupdft/pyref`) |
| L4–L5 NC/US/PAW SCF, forces, stress, DFT+U | Quantum ESPRESSO 7.5 / 7.6 (`loupdft/qe.py`) and central/Richardson finite differences |
| L5 Crystal GIPAW NMR | `loupdft/pyref/nmr.py` and QE-GIPAW 7.5 |
| Molecular GTO, gradients, GIAO NMR, TenXC | PySCF, ORCA, and central finite differences |
| Memory, init, race, and sync safety | `compute-sanitizer` (`tools/sanitize.sh`) with `LOUPDFT_ARENA_CHECK=1` |

## Running the test suite

### Standalone GPU host

Build `libloupdft.so` for your GPU, point `LOUPDFT_LIB` and `LOUPDFT_PSEUDO_DIR` at your build and UPF directory, and run `pytest`:

```bash
CUDA_ARCH=sm_89 tools/build.sh
export LOUPDFT_LIB="$HOME/build/loupdft/sm_89/libloupdft.so"
export LOUPDFT_PSEUDO_DIR="$HOME/loupdft_pseudo"

pytest -q tests/test_g0_core.py          # targeted gate
pytest -q tests/                         # full suite
```

Quantum ESPRESSO oracle tests (`loupdft/qe.py`) run `pw.x` from `LOUPDFT_PW` (default `~/qe-7.6/source/bin/pw.x`, version controlled by `LOUPDFT_QE_VERSION`) and cache results in `LOUPDFT_QE_CACHE` (default `tests/_qe_cache`). On machines without `pw.x`, set `LOUPDFT_QE_CACHE_ONLY=1` and point `LOUPDFT_QE_CACHE` at a pre-recorded cache directory; without either `pw.x` or a cache, QE tests are skipped automatically.

### Repository runner scripts

- **`tools/t.sh [pytest args]`:** Builds with `tools/build.sh`, summarizes compiler warnings, and executes `pytest` through the local GPU reservation wrapper (`tools/gpu.sh`).
- **`tools/ws_test.sh [pytest args]`:** Pushes the tree to a Linux workstation, compiles remotely (`ARCH=sm_89` by default; override `ARCH=sm_86` for Ampere cards), syncs `tests/_qe_cache`, and runs `pytest` on an idle workstation GPU.
- **`tools/sanitize.sh [memcheck initcheck racecheck synccheck]`:** Runs NVIDIA `compute-sanitizer` over `tools/sanitize_cases.py` with `LOUPDFT_ARENA_CHECK=1` so every arena buffer is checked individually for out-of-bounds reads, uninitialized scratch, and shared-memory hazards.

## Regenerating `xcgen` and `fftgen` headers

Generated headers (`src/operators/xc_generated.hpp`, `src/operators/xc_r2scan_generated.hpp`, `src/operators/molecular_wb97m.hpp`, and `src/operators/fused_x_generated.cuh`) are tracked in the repository, so normal builds do not invoke Python generators. Whenever you modify a generator, regenerate and self-test the output before committing:

```bash
# SymPy LDA & PBE kernels -> src/operators/xc_generated.hpp
python3 tools/xcgen/gen_xc.py

# Shared-variable reverse-mode r2SCAN -> src/operators/xc_r2scan_generated.hpp
python3 tools/xcgen/gen_r2scan.py
python3 tools/xcgen/gen_r2scan.py --check
python3 tools/xcgen/gen_r2scan.py --selftest

# Semilocal wB97M kernel -> src/operators/molecular_wb97m.hpp
python3 tools/xcgen/gen_wb97m.py

# Pruned & fused register x-FFT kernels -> src/operators/fused_x_generated.cuh
python3 tools/fftgen/gen_fused_x.py
python3 tools/fftgen/gen_fused_x.py --check
python3 tools/fftgen/gen_fused_x.py --selftest
```

## Building this documentation site

Install the pinned documentation toolchain from `tools/docs/requirements.txt` (`mkdocs==1.6.1`, `mkdocs-material==9.8.1`, `mkdocstrings==1.0.8`, `mkdocstrings-python==2.0.11`) and build in strict mode:

```bash
python3 -m pip install -r tools/docs/requirements.txt
python3 -m mkdocs build --strict --site-dir site
```

To preview locally with live reload while editing:

```bash
python3 -m mkdocs serve
```

`mkdocstrings` parses `loupdft/` statically without importing `libloupdft.so`, so documentation builds require neither a GPU nor the compiled C++ library. Because `mkdocs.yml` enables `strict: true` along with `omitted_files`, `absolute_links`, `unrecognized_links`, and `anchors` validation, any broken cross-link, missing API symbol, or unindexed page under `docs/` fails the build. Pushes to `main` touching `docs/`, `mkdocs.yml`, `loupdft/`, `tools/docs/requirements.txt`, or `.github/workflows/docs.yml` rebuild and publish the site automatically via `.github/workflows/docs.yml`.
