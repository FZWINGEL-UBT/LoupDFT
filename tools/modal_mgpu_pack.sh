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
cat > "$B/glibc_compat.c" << 'EOF'
#include <stdarg.h>
#include <stdint.h>
#include <sys/random.h>
int __real_vsscanf(const char*, const char*, va_list);
__asm__(".symver __real_vsscanf, vsscanf@GLIBC_2.2.5");
long __real_strtol(const char*, char**, int);
__asm__(".symver __real_strtol, strtol@GLIBC_2.2.5");
long long __real_strtoll(const char*, char**, int);
__asm__(".symver __real_strtoll, strtoll@GLIBC_2.2.5");
unsigned long __real_strtoul(const char*, char**, int);
__asm__(".symver __real_strtoul, strtoul@GLIBC_2.2.5");
int __wrap___isoc23_sscanf(const char* s, const char* fmt, ...) {
  va_list ap; va_start(ap, fmt); int r = __real_vsscanf(s, fmt, ap); va_end(ap); return r;
}
long __wrap___isoc23_strtol(const char* s, char** e, int b) { return __real_strtol(s, e, b); }
long long __wrap___isoc23_strtoll(const char* s, char** e, int b) { return __real_strtoll(s, e, b); }
unsigned long __wrap___isoc23_strtoul(const char* s, char** e, int b) { return __real_strtoul(s, e, b); }
uint32_t __wrap_arc4random(void) { uint32_t v = 0; if (getrandom(&v, sizeof(v), 0) < 0) return 0; return v; }
EOF
gcc -O2 -fPIC -c "$B/glibc_compat.c" -o "$B/glibc_compat.o"
ar rcs "$B/libglibc_compat.a" "$B/glibc_compat.o"
PACK_LDFLAGS="-L$B -lglibc_compat -static-libstdc++ -static-libgcc -Wl,--exclude-libs,ALL -Wl,--wrap=__isoc23_sscanf -Wl,--wrap=__isoc23_strtol -Wl,--wrap=__isoc23_strtoll -Wl,--wrap=__isoc23_strtoul -Wl,--wrap=arc4random"
for a in sm_80 sm_90; do
  rm -f "$B/$a/libloupdft.so"
  make -j"${JOBS:-12}" CUDA_ARCH=$a BUILD="$B" EXTRA_LDFLAGS="$PACK_LDFLAGS" > "$B-$a.log" 2>&1 || { tail -20 "$B-$a.log"; exit 1; }
  if readelf -V "$B/$a/libloupdft.so" | grep -qE "GLIBCXX_|GLIBC_2\.(3[6-9]|[4-9][0-9])"; then
    echo "ERROR: $B/$a/libloupdft.so has incompatible GLIBC/GLIBCXX version dependencies:"
    readelf -V "$B/$a/libloupdft.so" | grep -E "GLIBCXX_|GLIBC_2\.(3[6-9]|[4-9][0-9])"
    exit 1
  fi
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
