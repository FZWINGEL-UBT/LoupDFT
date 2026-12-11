#!/bin/bash
# On a Modal multi-GPU container (FastMACE's job runner, run from the unpacked bundle of
# tools/modal_mgpu_pack.sh): the multi-GPU tests on separate GPUs (NCCL, then the peer-copy path), then the
# strong-scaling runs of tools/mgpu_bench.py. Results to $OUT.
set -u
cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
case $cc in 8.*) arch=sm_80;; 9.*) arch=sm_90;; *) echo "no build for $cc"; exit 3;; esac
export LOUPDFT_LIB=$PWD/lib/$arch/libloupdft.so LOUPDFT_PSEUDO_DIR=$PWD/pseudo PYTHONPATH=$PWD
export PYTHONDONTWRITEBYTECODE=1
# the CUDA libraries (cuFFT, cuBLAS, cuSOLVER, NCCL) of the image's nvidia-* wheels
SP=$(python -c "import site; print(site.getsitepackages()[0])")
LIBS=$(find "$SP/nvidia" -name "lib*.so*" -printf "%h\n" 2>/dev/null | sort -u | tr '\n' ':')
export LD_LIBRARY_PATH=${LIBS}${LD_LIBRARY_PATH:-}
mkdir -p "$OUT"
nvidia-smi > "$OUT/nvidia-smi.txt"
nvidia-smi topo -m > "$OUT/topo.txt" 2>&1
ngpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
echo "gpus $ngpu arch $arch nccl $(find "$SP/nvidia" -name 'libnccl.so*' | head -1)" | tee "$OUT/env.txt"
( while true; do nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader >> "$OUT/gpu.log"; sleep 5; done ) &
LOUPDFT_TEST_GPUS2=0,1 LOUPDFT_TEST_GPUS3=0,1,2 timeout 900 python -m pytest -q -p no:cacheprovider \
  tests/test_multi_gpu.py > "$OUT/tests_nccl.log" 2>&1
echo "tests (nccl): $(tail -1 "$OUT/tests_nccl.log")"
LOUPDFT_NCCL=0 LOUPDFT_TEST_GPUS2=0,1 LOUPDFT_TEST_GPUS3=0,1,2 timeout 900 python -m pytest -q -p no:cacheprovider \
  tests/test_multi_gpu.py -k "si_sym or sio_real or nmr_group_matches" > "$OUT/tests_peer.log" 2>&1
echo "tests (peer): $(tail -1 "$OUT/tests_peer.log")"
counts="1,2"
[ "$ngpu" -ge 4 ] && counts="1,2,4"
[ "$ngpu" -ge 8 ] && counts="1,2,4,8"
python tools/mgpu_bench.py "$OUT/bench.json" --gpus "$counts" 2>&1 | tee "$OUT/bench.log"
