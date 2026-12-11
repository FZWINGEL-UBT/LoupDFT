#!/bin/bash
# In WSL: build libloupdft.so for A100 (sm_80) and H100/H200 (sm_90) from this tree and pack the bundle for
# tools/modal_mgpu_job.sh (the Python package, the tests, the tools, the pseudopotentials, the libraries).
#   tools/modal_mgpu_pack.sh OUT.tar.gz
# Build folders: $LOUPDFT_BUILD/<arch> (default ~/build/loupdft-mgpu).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=$(realpath -m "$1")
B=${LOUPDFT_BUILD:-$HOME/build/loupdft-mgpu}
mkdir -p "$B"
# Static hidden libstdc++/libgcc + glibc<=2.35 compat shims so a WSL (Ubuntu 24.04, glibc 2.39 / gcc 13)
# build runs on Ubuntu 22.04 (glibc 2.35) and Debian 12 Bookworm (glibc 2.36) Modal containers.
gcc -O2 -fPIC -c tools/mgpu_glibc_compat.c -o "$B/glibc_compat.o"
ar rcs "$B/libglibc_compat.a" "$B/glibc_compat.o"
PACK_LDFLAGS="-L$B -lglibc_compat -static-libstdc++ -static-libgcc -Wl,--exclude-libs,ALL -Wl,--wrap=__isoc23_sscanf -Wl,--wrap=__isoc23_strtol -Wl,--wrap=__isoc23_strtoll -Wl,--wrap=__isoc23_strtoul -Wl,--wrap=arc4random"
for a in sm_80 sm_90; do
  rm -f "$B/$a/libloupdft.so"
  make -j"${JOBS:-12}" CUDA_ARCH=$a BUILD="$B" EXTRA_LDFLAGS="$PACK_LDFLAGS" > "$B-$a.log" 2>&1 || { tail -20 "$B-$a.log"; exit 1; }
  readelf -V "$B/$a/libloupdft.so" > "$B-$a.versions"
  ldd -r "$B/$a/libloupdft.so" > "$B-$a.ldd" 2>&1
  if grep -E 'GLIBCXX_|GLIBC_2\.(3[6-9]|[4-9][0-9])|undefined symbol|not found' "$B-$a.versions" "$B-$a.ldd"; then
    echo "ERROR: incompatible ELF dependencies ($a)" >&2
    exit 1
  fi
done
S=$(mktemp -d "$HOME/build/mgpu-pack.XXXXXX")
trap 'rm -rf "$S"' EXIT
mkdir -p "$S/lib/sm_80" "$S/lib/sm_90" "$S/pseudo"
cp "$B/sm_80/libloupdft.so" "$S/lib/sm_80/"
cp "$B/sm_90/libloupdft.so" "$S/lib/sm_90/"
cp -r loupdft tests tools "$S/"
rm -rf "$S/tests/_qe_cache"
cp -r "${LOUPDFT_PSEUDO_DIR:-$HOME/loupdft_pseudo}/." "$S/pseudo/"
: > "$S/tests/__init__.py"
printf '%s\n' "${SOURCE_COMMIT:?provide SOURCE_COMMIT from Git Bash}" > "$S/.source_commit"
for a in sm_80 sm_90; do
  (cd "$S" && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$S:$S/tests" LOUPDFT_LIB="$S/lib/$a/libloupdft.so" \
    LOUPDFT_PSEUDO_DIR="$S/pseudo" python3 -c 'import loupdft._lib, tests.util, tests.test_nmr, test_paw, test_ultrasoft
from tools.mgpu_bench import _load_xyz_mol
lib = loupdft._lib.lib()
for key in ("ldft_gto_rank_layout", "ldft_gpu_mem_info_on", "ldft_gto_create_on", "ldft_gto_create_rs_on",
            "ldft_gto_snk_update", "ldft_gto_vxc_rs", "ldft_gto_rpa_ex"): getattr(lib, key)
print("import OK", [_load_xyz_mol(name).nao for name in ("ala4", "ala8")])')
done
tar --exclude=__pycache__ --exclude='*.pyc' -C "$S" -czf "$OUT" .
ls -la "$OUT"
