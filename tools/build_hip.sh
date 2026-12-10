#!/bin/bash
# Build libloupdft.so for AMD GPUs (ROCm / HIP) from the same sources as tools/build.sh (PLAN.md section 13).
#   tools/build_hip.sh                          # gfx90a (MI200), gfx942 (MI300), gfx1100 (RDNA3), one fat library
#   HIP_ARCH=gfx942 tools/build_hip.sh          # one target
# Objects and the library: $LOUPDFT_BUILD/<targets joined by '-'>/ (default ~/build/loupdft); the Python
# package finds it with LOUPDFT_ARCH=<that folder name> or LOUPDFT_LIB=<path>.
set -euo pipefail
cd "$(dirname "$0")/.."
export ROCM_PATH=${ROCM_PATH:-/opt/rocm}
export PATH=$ROCM_PATH/bin:$PATH
BUILD=${LOUPDFT_BUILD:-$HOME/build/loupdft}
make -j"${JOBS:-12}" GPU=hip BUILD="$BUILD" HIP_ARCH="${HIP_ARCH:-gfx90a,gfx942,gfx1100}" "$@"
