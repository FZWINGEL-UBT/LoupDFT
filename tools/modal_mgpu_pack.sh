#!/bin/bash
# In WSL: build libloupdft.so for A100 (sm_80) and H100/H200 (sm_90) from this tree and pack the bundle for
# tools/modal_mgpu_job.sh (the Python package, the tests, the tools, the pseudopotentials, the libraries).
#   tools/modal_mgpu_pack.sh OUT.tar.gz
# Build folders: $LOUPDFT_BUILD/<arch> (default ~/build/loupdft-mgpu).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=$(realpath -m "$1")
B=${LOUPDFT_BUILD:-$HOME/build/loupdft-mgpu}
for a in sm_80 sm_90; do
  make -j"${JOBS:-12}" CUDA_ARCH=$a BUILD="$B" > "$B-$a.log" 2>&1 || { tail -20 "$B-$a.log"; exit 1; }
done
S=$(mktemp -d "$HOME/build/mgpu-pack.XXXXXX")
mkdir -p "$S/lib/sm_80" "$S/lib/sm_90" "$S/pseudo"
cp "$B/sm_80/libloupdft.so" "$S/lib/sm_80/"
cp "$B/sm_90/libloupdft.so" "$S/lib/sm_90/"
cp -r loupdft tests tools "$S/"
rm -rf "$S/tests/_qe_cache"
cp -r "${LOUPDFT_PSEUDO_DIR:-$HOME/loupdft_pseudo}/." "$S/pseudo/"
git rev-parse --short HEAD 2>/dev/null > "$S/.source_commit" || echo mgpu > "$S/.source_commit"
tar -C "$S" -czf "$OUT" .
rm -rf "$S"
ls -la "$OUT"
