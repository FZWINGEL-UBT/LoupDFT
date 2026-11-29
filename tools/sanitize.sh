#!/bin/bash
# compute-sanitizer over the cases of tools/sanitize_cases.py, on the local GPU under the reservation
# (blueprint, Track 7, silent failure 10: stream races and uninitialised buffers).
#   tools/sanitize.sh [tool ...] [-- case ...]      tools: memcheck initcheck racecheck synccheck (default all)
# The arena runs in its checked mode (LOUPDFT_ARENA_CHECK=1: a cudaMalloc per buffer). Reports in
# .scratch/sanitize/<tool>.log; only reports that name a kernel of the engine (namespace ldft or a
# generated kernel) count, cuFFT's and cuBLAS's own kernels are listed apart.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${LOUPDFT_PY:-$HOME/environments/loupdft/bin/python}
CS=${COMPUTE_SANITIZER:-/usr/local/cuda/bin/compute-sanitizer}
tools=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do tools+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
[ ${#tools[@]} -eq 0 ] && tools=(memcheck initcheck racecheck synccheck)
tools/build.sh >/dev/null 2>&1 || { echo "BUILD FAILED"; exit 1; }
mkdir -p .scratch/sanitize
status=0
for t in "${tools[@]}"; do
  extra=()
  case "$t" in
    memcheck) extra=(--leak-check no --padding 64) ;;
    initcheck) extra=() ;;
    racecheck) extra=(--racecheck-report hazard) ;;
  esac
  log=.scratch/sanitize/$t.log
  echo "== $t"
  LOUPDFT_ARENA_CHECK=1 tools/gpu.sh "sanitize $t" "$CS" --tool "$t" "${extra[@]}" --print-limit 200 \
    --error-exitcode 3 "$PY" tools/sanitize_cases.py "$@" >"$log" 2>&1
  rc=$?
  grep -E "^[a-z_0-9]+: E = " "$log"
  echo "exit $rc; $(grep -c '^=========     ' "$log") report lines; summary:"
  grep -E "ERROR SUMMARY|RACECHECK SUMMARY|Error:|Invalid|Uninitialized|hazard" "$log" | sort | uniq -c | sort -rn | head -20
  [ $rc -ne 0 ] && status=1
done
exit $status
