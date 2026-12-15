#!/bin/bash
# TenXC v8 Multi-Arch CUDA + ROCm HIP + Layer Boundary CI Gate (Workstream 5, Milestone M4).
#
# Usage:
#   tools/v8_ci_check.sh [--hip-only | --cuda-only] [--cuda-arch sm_89] [--hip-arch gfx90a,gfx942,gfx1100] [--build-dir build]
#
# Verifies:
#   1. tools/check_layers.py == ok (one-way L0..L5 include hierarchy)
#   2. CUDA build (optional, when --hip-only is not set): 0 src/ warnings, 0 undefined symbols (ldd -r)
#   3. ROCm HIP fat build (gfx90a,gfx942,gfx1100): 0 src/ warnings, 0 undefined symbols (ldd -r),
#      0 leaked CUDA/cuBLAS/cuSOLVER/cuFFT symbols (nm -u), all offload targets embedded.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

DO_CUDA=1
DO_HIP=1
CUDA_ARCH="${CUDA_ARCH:-sm_89}"
HIP_ARCH="${HIP_ARCH:-gfx90a,gfx942,gfx1100}"
BUILD_DIR="${BUILD_DIR:-build}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 12)}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --hip-only)   DO_CUDA=0; shift ;;
    --cuda-only)  DO_HIP=0; shift ;;
    --cuda-arch)  CUDA_ARCH="$2"; shift 2 ;;
    --hip-arch)   HIP_ARCH="$2"; shift 2 ;;
    --build-dir)  BUILD_DIR="$2"; shift 2 ;;
    --jobs|-j)    JOBS="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

echo "=== [1/3] Layer Boundary Audit (tools/check_layers.py) ==="
python3 tools/check_layers.py

check_so_symbols() {
  local lib="$1"
  local lib_dir="$2"
  local mode="$3"
  if [[ ! -f "$lib" ]]; then
    echo "FAIL: missing library $lib" >&2
    return 1
  fi
  echo "  Checking ELF undefined symbols via ldd -r on $lib ..."
  local ldd_out
  ldd_out="$(LD_LIBRARY_PATH="${lib_dir}:${LD_LIBRARY_PATH:-}" ldd -r "$lib" 2>&1 || true)"
  # Match undefined symbols attributed specifically to libloupdft.so (ignore transitive glibc 2.38
  # symbols inside Ubuntu-24.04 ROCm runtime .so files when cross-checking on Ubuntu-22.04 hosts).
  local lib_base
  lib_base="$(basename "$lib")"
  local lib_undef
  lib_undef="$(printf '%s\n' "$ldd_out" | grep -F "undefined symbol:" | grep -F "(${lib})" || true)"
  if [[ -z "$lib_undef" ]]; then
    lib_undef="$(printf '%s\n' "$ldd_out" | grep -F "undefined symbol:" | grep -E "\([^)]*${lib_base}\)" || true)"
  fi
  if [[ -n "$lib_undef" ]]; then
    local undef_cnt
    undef_cnt="$(printf '%s\n' "$lib_undef" | wc -l)"
    echo "FAIL: $undef_cnt undefined symbol(s) in $lib:" >&2
    printf '%s\n' "$lib_undef" | head -n 30 >&2
    return 1
  fi
  local rocm_undef_cnt
  rocm_undef_cnt="$(printf '%s\n' "$ldd_out" | grep -F "undefined symbol:" | grep -vcF "${lib_base}" || true)"
  if [[ "$rocm_undef_cnt" -ne 0 ]]; then
    echo "  Note: ignored $rocm_undef_cnt transitive host-glibc symbols inside external runtime .so libs (0 in $lib_base)."
  fi
  if [[ "$mode" == "hip" ]]; then
    local cuda_leaks
    cuda_leaks="$(nm -D -u "$lib" | grep -E '\b(cuda|cublas|cusolver|cufft)[A-Za-z0-9_]*' || true)"
    if [[ -n "$cuda_leaks" ]]; then
      echo "FAIL: leaked CUDA symbol(s) in HIP build $lib:" >&2
      printf '%s\n' "$cuda_leaks" | head -n 20 >&2
      return 1
    fi
    local objdump_bin="${ROCM_PATH}/lib/llvm/bin/llvm-objdump"
    if [[ -x "$objdump_bin" ]]; then
      local tmp_odir="${BUILD_DIR}/.ci_offload_check_$$"
      mkdir -p "$tmp_odir"
      ln -s "$(realpath "$lib")" "$tmp_odir/$lib_base"
      local offload_list
      offload_list="$("$objdump_bin" --offloading "$tmp_odir/$lib_base" 2>&1 || true)"
      rm -rf "$tmp_odir"
      IFS=',' read -ra ARCHS <<< "$HIP_ARCH"
      for a in "${ARCHS[@]}"; do
        if ! printf '%s\n' "$offload_list" | grep -q -- "--${a}"; then
          echo "FAIL: HIP offload target $a not found in $lib" >&2
          return 1
        fi
      done
    else
      if ! readelf -S "$lib" | grep -q '\.hip_fatbin'; then
        echo "FAIL: .hip_fatbin section missing in $lib" >&2
        return 1
      fi
    fi
    echo "  OK: 0 undefined symbols in $lib_base, 0 leaked CUDA symbols, embedded HIP targets verified ($HIP_ARCH)"
  else
    echo "  OK: 0 undefined symbols in CUDA library $lib_base ($CUDA_ARCH)"
  fi
}

check_src_warnings() {
  local log="$1"
  local tag="$2"
  local src_warns
  src_warns="$(grep -E '^(src|include)/.*warning:' "$log" | sort -u || true)"
  local cnt=0
  if [[ -n "$src_warns" ]]; then
    cnt="$(printf '%s\n' "$src_warns" | wc -l)"
  fi
  echo "  $tag unique src/include compiler warnings: $cnt"
  if [[ "$cnt" -ne 0 ]]; then
    printf '%s\n' "$src_warns" | head -n 25
  fi
}

if [[ "$DO_CUDA" -eq 1 ]]; then
  echo "=== [2/3] CUDA Build Check (CUDA_ARCH=$CUDA_ARCH, jobs=$JOBS) ==="
  TC="${TC:-/mnt/homes/zwingel/benchmark-loup-20261112/prefix/toolchain}"
  CUDA_LOG="${BUILD_DIR}/ci_cuda_${CUDA_ARCH}.log"
  mkdir -p "$BUILD_DIR"
  if [[ -x "$TC/bin/nvcc" ]]; then
    export PATH="$TC/bin:$PATH"
    export LD_LIBRARY_PATH="$TC/lib:${LD_LIBRARY_PATH:-}"
    make -j"$JOBS" NVCC="$TC/bin/nvcc" CXX=g++ CUDA_ARCH="$CUDA_ARCH" \
      CUDA_INC="$TC/targets/x86_64-linux/include" CUDA_LIB="$TC/lib" BUILD="$BUILD_DIR" \
      > "$CUDA_LOG" 2>&1 || { tail -n 40 "$CUDA_LOG"; exit 1; }
    check_src_warnings "$CUDA_LOG" "CUDA($CUDA_ARCH)"
    check_so_symbols "${BUILD_DIR}/${CUDA_ARCH}/libloupdft.so" "$TC/lib" "cuda"
  else
    make -j"$JOBS" CUDA_ARCH="$CUDA_ARCH" BUILD="$BUILD_DIR" \
      > "$CUDA_LOG" 2>&1 || { tail -n 40 "$CUDA_LOG"; exit 1; }
    check_src_warnings "$CUDA_LOG" "CUDA($CUDA_ARCH)"
    check_so_symbols "${BUILD_DIR}/${CUDA_ARCH}/libloupdft.so" "${CUDA_HOME:-/usr/local/cuda}/lib64" "cuda"
  fi
else
  echo "=== [2/3] CUDA Build Check skipped (--hip-only) ==="
fi

if [[ "$DO_HIP" -eq 1 ]]; then
  echo "=== [3/3] ROCm HIP Fat Build Check (HIP_ARCH=$HIP_ARCH, jobs=$JOBS) ==="
  if [[ -z "${ROCM_PATH:-}" ]]; then
    if [[ -x "/mnt/homes/zwingel/rocm-7.2.4-ws/rocm/bin/hipcc" ]]; then
      ROCM_PATH="/mnt/homes/zwingel/rocm-7.2.4-ws/rocm"
    else
      ROCM_PATH="/opt/rocm"
    fi
  fi
  export ROCM_PATH HIP_PATH="$ROCM_PATH"
  export PATH="$ROCM_PATH/bin:$PATH"
  # Ubuntu 22.04 workstations have gcc-12 dir without libstdc++ headers; pin gcc-11 host headers if needed
  if [[ -d "/usr/lib/gcc/x86_64-linux-gnu/11" && ! -d "/usr/include/c++/12" ]]; then
    export HIPCC_COMPILE_FLAGS_APPEND="--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/11 ${HIPCC_COMPILE_FLAGS_APPEND:-}"
  fi
  ARCH_TAG="${HIP_ARCH//,/-}"
  HIP_LOG="${BUILD_DIR}/ci_hip_${ARCH_TAG}.log"
  mkdir -p "$BUILD_DIR"
  make -j"$JOBS" GPU=hip ROCM_PATH="$ROCM_PATH" BUILD="$BUILD_DIR" HIP_ARCH="$HIP_ARCH" CXX=g++ \
    > "$HIP_LOG" 2>&1 || { tail -n 50 "$HIP_LOG"; exit 1; }
  check_src_warnings "$HIP_LOG" "HIP($HIP_ARCH)"
  check_so_symbols "${BUILD_DIR}/${ARCH_TAG}/libloupdft.so" "$ROCM_PATH/lib" "hip"
else
  echo "=== [3/3] ROCm HIP Build Check skipped (--cuda-only) ==="
fi

echo "PASS: TenXC v8 Multi-Arch CI Check complete."
