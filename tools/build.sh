#!/bin/bash
# Build libloupdft.so in WSL. Objects and the library go to $LOUPDFT_BUILD (default ~/build/loupdft).
#   tools/build.sh            # sm_120 (local RTX 5060 Ti)
#   CUDA_ARCH=sm_89 tools/build.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=/usr/local/cuda/bin:$PATH
ARCH=${CUDA_ARCH:-sm_120}
BUILD=${LOUPDFT_BUILD:-$HOME/build/loupdft}
make -j"${JOBS:-12}" BUILD="$BUILD" CUDA_ARCH="$ARCH" "$@"
