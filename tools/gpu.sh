#!/bin/bash
# Run a command on the local GPU under the shared reservation (FastMACE's local_gpu.py queue).
#   tools/gpu.sh "g0 tests" $PY -m pytest -q tests/test_g0_core.py
# Every local process that touches the GPU goes through this script.
set -euo pipefail
purpose="$1"
shift
cd "$(dirname "$0")/.."
export LOUPDFT_LIB=${LOUPDFT_LIB:-$HOME/build/loupdft/${CUDA_ARCH:-sm_120}/libloupdft.so}
export PATH=/usr/lib/wsl/lib:$PATH
export PYTHONDONTWRITEBYTECODE=1
exec python3 /mnt/d/Margraf/FastMACE/tools/ci/local_gpu.py run --purpose "loupdft: $purpose" \
  --wait-minutes "${WAIT_MIN:-120}" -- "$@"
