#!/bin/bash
# From Git Bash on the PC: run a local shell script in the committed tree's run directory on the first
# workstation whose GPU has no process, under the GPU guard. For timing jobs: the PC's GPU is for tests only.
#   tools/ws_job.sh script.sh [host ...]        (default hosts: murphy trillian leeloo leto)
# The tree must have been pushed and built before (tools/ws_push.sh leto, or tools/ws_test.sh). The script
# runs with the run directory as working directory and $PY as the Python of the workstation environment;
# its output is kept as <script name>.log in the run directory. Exit status: the script's (or the guard's).
set -euo pipefail
S=/c/Windows/System32/OpenSSH
R=/mnt/homes/zwingel/loupdft
ARCH=${ARCH:-sm_89}
JOB=$1
shift
HOSTS=${*:-murphy trillian leeloo leto}
cd "$(dirname "$0")/.."
# SHA=<commit> runs in an earlier pushed tree (when later commits changed only documents)
SHA=${SHA:-$(git rev-parse --short HEAD)}
RUN=$R/$SHA-$ARCH
NAME=$(basename "$JOB")
HOST=""
# a host qualifies when its GPU has no process and is of the build's architecture (sm_89 -> 8.9: trillian's
# 8.6 cannot run an sm_89 build)
CAP=$(echo "${ARCH#sm_}" | sed 's/\(.*\)\(.\)$/\1.\2/')
for h in $HOSTS; do
  q=$($S/ssh.exe -o BatchMode=yes -o ConnectTimeout=8 "$h" "echo \$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l) \$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)" 2>/dev/null || echo "99 none")
  read -r n cap <<< "$q"
  if [ "$cap" != "$CAP" ]; then echo "skip $h: compute capability $cap, the build is $ARCH"; continue; fi
  if [ "$n" = "0" ]; then HOST=$h; break; fi
done
[ -n "$HOST" ] || { echo "no workstation with a free GPU of $ARCH"; exit 2; }
$S/scp.exe -q -o BatchMode=yes "$JOB" "$HOST":$R/stage/$NAME
echo "job $NAME on $HOST in $RUN"
set +e
$S/ssh.exe -o BatchMode=yes "$HOST" "[ -d $RUN/build/$ARCH ] || { echo 'tree not built: run tools/ws_push.sh leto'; exit 3; }; cd $RUN && LOUPDFT_PYENV=/mnt/homes/zwingel/environments/loupdft \
  bash tools/ws_run.sh $RUN $ARCH -- bash $R/stage/$NAME > $RUN/$NAME.log 2>&1; rc=\$?; cat $RUN/$NAME.log; exit \$rc"
rc=$?
set -e
echo "exit status $rc (log: $HOST:$RUN/$NAME.log)"
exit $rc
