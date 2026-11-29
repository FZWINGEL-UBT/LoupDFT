#!/bin/bash
# From Git Bash on the PC: archive the committed tree, copy it to a workstation's NFS home and build it.
#   tools/ws_push.sh [host] [arch]        (default murphy, sm_89)
# WORKTREE=1: the tracked files as they are in the working tree (a commit object of git stash create, no ref
# changed), for testing before a commit; the run directory is named after that object.
# REV=<commit>: that tree instead (e.g. a git stash create object made earlier: a snapshot to test while editing).
# Prints the run directory. Needs the university VPN; uses Windows OpenSSH (the host aliases live there).
set -euo pipefail
HOST=${1:-murphy}
ARCH=${2:-sm_89}
S=/c/Windows/System32/OpenSSH
R=/mnt/homes/zwingel/loupdft
cd "$(dirname "$0")/.."
REV=${REV:-HEAD}
if [ "${WORKTREE:-0}" = 1 ]; then REV=$(git stash create); REV=${REV:-HEAD}; fi
SHA=$(git rev-parse --short "$REV")
mkdir -p .scratch
git archive --format=tar.gz -o .scratch/loupdft-$SHA.tar.gz "$REV"
$S/ssh.exe -o BatchMode=yes "$HOST" "mkdir -p $R/stage"
$S/scp.exe -q -o BatchMode=yes .scratch/loupdft-$SHA.tar.gz tools/ws_setup.sh "$HOST":$R/stage/
# the build's exit status decides (its last lines are shown either way)
$S/ssh.exe -o BatchMode=yes "$HOST" "cd $R && bash stage/ws_setup.sh $R/$SHA-$ARCH stage/loupdft-$SHA.tar.gz $ARCH > stage/setup-$SHA.log 2>&1; rc=\$?; tail -2 stage/setup-$SHA.log; [ \$rc -eq 0 ] && ln -sfn $R/pseudo $R/$SHA-$ARCH/pseudo; exit \$rc"
echo "RUN=$R/$SHA-$ARCH"
