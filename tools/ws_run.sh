#!/bin/bash
# Run a command of a LoupDFT tree on a workstation under the GPU guard (refuses to start while another
# process is on the GPU and stops when one appears).
#   ws_run.sh RUNDIR [ARCH] -- command ...
set -euo pipefail
RUN=$1
shift
ARCH=sm_89
if [ "$1" != "--" ]; then ARCH=$1; shift; fi
shift
TC=/mnt/homes/zwingel/benchmark-loup-20261112/prefix/toolchain
E=${LOUPDFT_PYENV:-/mnt/homes/zwingel/environments/mace_cueq_latest}
cd "$RUN"
export LOUPDFT_LIB=$RUN/build/$ARCH/libloupdft.so
export LOUPDFT_PSEUDO_DIR=$RUN/pseudo
export LD_LIBRARY_PATH=$TC/lib:${LD_LIBRARY_PATH:-}
export PYTHONDONTWRITEBYTECODE=1
export PY=$E/bin/python
exec "$E/bin/python" /mnt/homes/zwingel/loupmd-s140-20261119/gpu_guard.py "$@"
