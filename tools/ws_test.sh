#!/bin/bash
# From Git Bash on the PC: build the committed tree on leto (52 cores) and run the test suite on the first
# workstation whose GPU has no process, under the GPU guard. Long suite runs belong there, not on the PC.
#   tools/ws_test.sh [pytest arguments]        (default: tests/)
# BUILD_HOST=<host> builds there instead of on leto (e.g. while a suite runs on leto); WORKTREE=1 tests the
# working tree's tracked files (tools/ws_push.sh).
# Quantum ESPRESSO is not installed on the workstations: the cached reference results (tests/_qe_cache/*.json,
# made on the PC) are copied along and served from there; a test whose reference is missing fails loudly.
# The script's exit status is pytest's (or the build's, or the guard's); the full log stays in the run
# directory as pytest.log.
set -euo pipefail
S=/c/Windows/System32/OpenSSH
R=/mnt/homes/zwingel/loupdft
ARCH=${ARCH:-sm_89}
cd "$(dirname "$0")/.."
B=${BUILD_HOST:-leto}
OUT=$(bash tools/ws_push.sh "$B" "$ARCH") || { echo "$OUT" | tail -20; echo "push or build failed"; exit 1; }
RUN=$(echo "$OUT" | sed -n 's/^RUN=//p')
[ -n "$RUN" ] || { echo "push or build failed"; exit 1; }
tar -C tests/_qe_cache -czf .scratch/qe_cache.tar.gz --exclude='run_*' .
$S/scp.exe -q -o BatchMode=yes .scratch/qe_cache.tar.gz tools/ws_env.sh "$B":$R/stage/
# each reference renamed into place, so a suite running meanwhile never reads a half-written one
$S/ssh.exe -o BatchMode=yes "$B" "set -e; mkdir -p $R/qe_cache; T=\$(mktemp -d $R/qe_cache_in.XXXXXX); \
  tar -C \$T -xzf $R/stage/qe_cache.tar.gz; find \$T -maxdepth 1 -type f -exec mv -f {} $R/qe_cache/ \\; ; \
  rmdir \$T; bash $R/stage/ws_env.sh"
HOST=""
for h in $B leto murphy trillian leeloo; do
  n=$($S/ssh.exe -o BatchMode=yes -o ConnectTimeout=8 "$h" "nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l" 2>/dev/null || echo 99)
  if [ "$n" = "0" ]; then HOST=$h; break; fi
done
[ -n "$HOST" ] || { echo "no workstation with a free GPU"; exit 2; }
echo "tests on $HOST from $RUN"
ARGS=${*:-tests/}
set +e
$S/ssh.exe -o BatchMode=yes "$HOST" "cd $RUN && LOUPDFT_QE_CACHE=$R/qe_cache LOUPDFT_QE_CACHE_ONLY=1 LOUPDFT_PYENV=/mnt/homes/zwingel/environments/loupdft \
  bash tools/ws_run.sh $RUN $ARCH -- /mnt/homes/zwingel/environments/loupdft/bin/python -m pytest -q -p no:cacheprovider \
  --basetemp=$RUN/pytest-tmp $ARGS > $RUN/pytest.log 2>&1; rc=\$?; grep -v -E 'Deprecation|_set_no_error' $RUN/pytest.log | tail -25; exit \$rc"
rc=$?
set -e
echo "exit status $rc (log: $HOST:$RUN/pytest.log)"
exit $rc
