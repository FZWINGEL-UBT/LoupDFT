#!/bin/bash
# On a Modal multi-GPU container (FastMACE's job runner, run from the unpacked bundle of
# tools/modal_mgpu_pack.sh): the multi-GPU tests (PW + GTO) on separate GPUs (NCCL, then peer-copy),
# then the strong-scaling runs of tools/mgpu_bench.py. Results to $OUT.
set -u
cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
case $cc in 8.*) arch=sm_80;; 9.*) arch=sm_90;; *) echo "no build for $cc"; exit 3;; esac
export LOUPDFT_LIB=$PWD/lib/$arch/libloupdft.so LOUPDFT_PSEUDO_DIR=$PWD/pseudo
export PYTHONPATH="$PWD:$PWD/tests${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
# Ensure local tests/ is a regular package so site-packages/tests/__init__.py cannot shadow `from tests import ...`
[ -f "$PWD/tests/__init__.py" ] || : > "$PWD/tests/__init__.py"
# the CUDA libraries (cuFFT, cuBLAS, cuSOLVER, NCCL) of the image's nvidia-* wheels
SP=$(python -c "import site; print(site.getsitepackages()[0])")
LIBS=$(find "$SP/nvidia" -name "lib*.so*" -printf "%h\n" 2>/dev/null | sort -u | tr '\n' ':')
export LD_LIBRARY_PATH=${LIBS}${LD_LIBRARY_PATH:-}
mkdir -p "$OUT"
nvidia-smi > "$OUT/nvidia-smi.txt"
nvidia-smi topo -m > "$OUT/topo.txt" 2>&1
ngpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
echo "gpus $ngpu arch $arch nccl $(find "$SP/nvidia" -name 'libnccl.so*' | head -1)" | tee "$OUT/env.txt"
# Install PySCF (needed for Stage D molecular GTO tests & ala4/ala8 benchmarks; numpy/scipy/h5py already in image)
python -c "import pyscf" 2>/dev/null || pip install -q --no-deps pyscf
# Upfront smoke check: fail fast if libloupdft.so cannot load or site-packages/tests shadows repo tests/
python -c "import sys; sys.path.insert(0, '$PWD'); import tests.util, tests.test_nmr, loupdft._lib, pyscf; assert tests.util.__file__.startswith('$PWD/tests/') and tests.test_nmr.__file__.startswith('$PWD/tests/'), (tests.util.__file__, tests.test_nmr.__file__); loupdft._lib.lib(); print('smoke ok, pyscf', pyscf.__version__)" || exit 1
( while true; do nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader >> "$OUT/gpu.log"; sleep 5; done ) </dev/null >/dev/null 2>&1 &
MON_PID=$!
trap 'kill "$MON_PID" 2>/dev/null || true; wait "$MON_PID" 2>/dev/null || true' EXIT
# 1. Plane-wave + Crystal NMR + Molecular GTO multi-GPU tests (NCCL)
LOUPDFT_TEST_GPUS2=0,1 LOUPDFT_TEST_GPUS3=0,1,2 timeout 600 python -c "import sys; sys.path[:0] = ['$PWD', '$PWD/tests']; import pytest; raise SystemExit(pytest.main(['-q', '-p', 'no:cacheprovider', 'tests/test_multi_gpu.py', 'tests/test_multi_gpu_gto.py']))" > "$OUT/tests_nccl.log" 2>&1
echo "tests (nccl): $(tail -1 "$OUT/tests_nccl.log")"
# 2. Peer-copy path tests (LOUPDFT_NCCL=0) for both PW/NMR and GTO
LOUPDFT_NCCL=0 LOUPDFT_TEST_GPUS2=0,1 LOUPDFT_TEST_GPUS3=0,1,2 timeout 300 python -c "import sys; sys.path[:0] = ['$PWD', '$PWD/tests']; import pytest; raise SystemExit(pytest.main(['-q', '-p', 'no:cacheprovider', 'tests/test_multi_gpu.py', 'tests/test_multi_gpu_gto.py', '-k', 'si_sym or sio_real or nmr_group_matches or test_mgpu_df_operators_h2o[1-0,1] or test_mgpu_grid_and_cosx_h2o[0,1]']))" > "$OUT/tests_peer.log" 2>&1
echo "tests (peer): $(tail -1 "$OUT/tests_peer.log")"
# 3. Strong-scaling benchmark (PW Stages A/B/C + Molecular GTO Stage D)
counts="1,2"
[ "$ngpu" -ge 4 ] && counts="1,2,4"
[ "$ngpu" -ge 8 ] && counts="1,2,4,8"
python tools/mgpu_bench.py "$OUT/bench.json" --gpus "$counts" 2>&1 | tee "$OUT/bench.log"
