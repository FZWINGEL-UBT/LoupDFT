#!/bin/bash
# Run inside the unpacked bundle. --collect-only needs LOUPDFT_LIB and an existing Python environment;
# it does not inspect the GPU, install dependencies or run a calculation.
set -euo pipefail
: "${OUT:?set OUT to the result directory}"
mkdir -p "$OUT"
if [[ ${1:-} != --collect-only ]]; then rm -f "$OUT/bench.json" "$OUT/bench.log"; fi
export LOUPDFT_PSEUDO_DIR=$PWD/pseudo PYTHONPATH="$PWD:$PWD/tests${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export LOUPDFT_TEST_GPUS2=0,1 LOUPDFT_TEST_GPUS3=0,1,2
unset LOUPDFT_GTO_GPUS
if [[ ${1:-} == --collect-only ]]; then
  : "${LOUPDFT_LIB:?set LOUPDFT_LIB to the unpacked library}"
else
  nvidia-smi > "$OUT/nvidia-smi.txt"
  nvidia-smi --query-gpu=index,name,uuid --format=csv,noheader > "$OUT/cards.txt"
  # VM drivers can expose all GPUs without exposing the host's NVLink / NUMA topology.
  if ! nvidia-smi topo -m > "$OUT/topo.txt" 2>&1; then
    echo "GPU topology unavailable; see topo.txt. Testing communication on the visible GPUs." >&2
  fi
  mapfile -t cards < <(nvidia-smi --query-gpu=compute_cap --format=csv,noheader)
  ngpu=${#cards[@]}
  if (( ngpu >= 4 )); then export LOUPDFT_TEST_GPUS4=0,1,2,3; fi
  (( ngpu >= 3 )) || { echo 'the three-rank tests require at least three distinct GPUs' >&2; exit 3; }
  case ${cards[0]} in 8.*) arch=sm_80;; 9.*) arch=sm_90;; *) echo "no build for ${cards[0]}" >&2; exit 3;; esac
  export LOUPDFT_LIB=$PWD/lib/$arch/libloupdft.so
  sp=$(python -c 'import site; print(site.getsitepackages()[0])')
  if [[ -d $sp/nvidia ]]; then
    libs=$(find "$sp/nvidia" -name 'lib*.so*' -printf '%h\n' | sort -u | paste -sd:)
    export LD_LIBRARY_PATH=${libs}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  fi
  echo "gpus $ngpu arch $arch source $(<.source_commit)" | tee "$OUT/env.txt"
  python -c 'import pyscf' 2>/dev/null || python -m pip install -q --no-deps pyscf
fi
python -c 'from pathlib import Path
import tests.util, tests.test_nmr, tests.test_multi_gpu, tests.test_multi_gpu_gto, pyscf, loupdft._lib
from tools.mgpu_bench import _load_xyz_mol
for module in (tests.util, tests.test_nmr, tests.test_multi_gpu, tests.test_multi_gpu_gto):
    if Path(module.__file__).parent != Path.cwd()/"tests": raise ImportError(module.__file__)
lib = loupdft._lib.lib()
for sym in ("ldft_gpu_mem_info_on", "ldft_gto_create_mgpu", "ldft_gto_rank_layout"): getattr(lib, sym)
print("smoke ok", pyscf.__version__, [_load_xyz_mol(n).nao for n in ("ala4", "ala8")])' 2>&1 | tee "$OUT/smoke.log"
files=(tests/test_multi_gpu.py tests/test_multi_gpu_gto.py)
peer='si_sym or sio_real or nmr_group_matches or mgpu_df_operators_h2o or mgpu_grid_and_cosx_h2o'
run_tests() {
  local name=$1 seconds=$2
  shift 2
  timeout -k 10 "$seconds" python -m pytest -q -p no:cacheprovider -x "${files[@]}" "$@" 2>&1 | tee "$OUT/$name.log"
}
run_tests collect_nccl 90 --collect-only
run_tests collect_peer 90 --collect-only -k "$peer"
[[ ${1:-} != --collect-only ]] || exit 0
(while true; do nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader >> "$OUT/gpu.log"; sleep 5; done) </dev/null >/dev/null 2>&1 &
MON_PID=$!
trap 'kill "$MON_PID" 2>/dev/null || true; wait "$MON_PID" 2>/dev/null || true' EXIT
export LOUPDFT_NCCL=1
run_tests tests_nccl 600
LOUPDFT_NCCL=0 run_tests tests_peer 300 -k "$peer"
counts=1,2
if (( ngpu >= 8 )); then counts=1,2,4,8; elif (( ngpu >= 4 )); then counts=1,2,4; fi
timeout -k 10 1830 python tools/mgpu_bench.py "$OUT/bench.json" --gpus "$counts" 2>&1 | tee "$OUT/bench.log"
