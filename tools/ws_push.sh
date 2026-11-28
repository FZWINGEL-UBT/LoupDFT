#!/bin/bash
# From Git Bash on the PC: archive the committed tree, copy it to a workstation's NFS home and build it.
#   tools/ws_push.sh [host] [arch]        (default murphy, sm_89)
# Prints the run directory. Needs the university VPN; uses Windows OpenSSH (the host aliases live there).
set -euo pipefail
HOST=${1:-murphy}
ARCH=${2:-sm_89}
S=/c/Windows/System32/OpenSSH
R=/mnt/homes/zwingel/loupdft
cd "$(dirname "$0")/.."
SHA=$(git rev-parse --short HEAD)
mkdir -p .scratch
git archive --format=tar.gz -o .scratch/loupdft-$SHA.tar.gz HEAD
$S/ssh.exe -o BatchMode=yes "$HOST" "mkdir -p $R/stage"
$S/scp.exe -q -o BatchMode=yes .scratch/loupdft-$SHA.tar.gz tools/ws_setup.sh "$HOST":$R/stage/
$S/ssh.exe -o BatchMode=yes "$HOST" "cd $R && bash stage/ws_setup.sh $R/$SHA-$ARCH stage/loupdft-$SHA.tar.gz $ARCH 2>&1 | tail -2 && ln -sfn $R/pseudo $R/$SHA-$ARCH/pseudo"
echo "RUN=$R/$SHA-$ARCH"
