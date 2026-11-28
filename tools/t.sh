#!/bin/bash
# Build, then run pytest on the local GPU under the reservation.
#   tools/t.sh tests/test_g0_core.py -k fft
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${LOUPDFT_PY:-$HOME/environments/mace_cueq_latest/bin/python}
LOG=$(mktemp)
if ! tools/build.sh >"$LOG" 2>&1; then
  grep -v -E "^make|^mkdir|nvcc |g\+\+ " "$LOG" | tail -"${BUILD_TAIL:-60}"
  echo "BUILD FAILED"
  rm -f "$LOG"
  exit 1
fi
grep -E "warning" "$LOG" | sort -u | head -15 || true
rm -f "$LOG"
exec tools/gpu.sh "pytest $*" "$PY" -m pytest -q -p no:cacheprovider "$@"
