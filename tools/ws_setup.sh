#!/bin/bash
# Unpack and build a LoupDFT tree on a workstation (run there, from the NFS home).
#   ws_setup.sh RUNDIR ARCHIVE.tar.gz [ARCH]
# The toolchain is the CUDA 13.2 one under the NFS home; nvcc uses the system g++.
set -euo pipefail
RUN=$1
ARCHIVE=$2
ARCH=${3:-sm_89}
TC=/mnt/homes/zwingel/benchmark-loup-20261112/prefix/toolchain
mkdir -p "$RUN"
tar -xzf "$ARCHIVE" -C "$RUN"
cd "$RUN"
export PATH=$TC/bin:$PATH
make -j"$(nproc)" NVCC=$TC/bin/nvcc CXX=g++ CUDA_ARCH="$ARCH" CUDA_INC=$TC/targets/x86_64-linux/include \
  CUDA_LIB=$TC/lib BUILD=build > build.log 2>&1 || { grep -E "error:|Error [0-9]|fatal" build.log | head -30; echo BUILD FAILED; exit 1; }
ls -la build/"$ARCH"/libloupdft.so
echo BUILD OK
