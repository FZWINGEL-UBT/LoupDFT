"""Direct CUDA digit comparison, including the generated-left product contract."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest

from loupdft._lib import lib_path


def test_ozaki_signed_digits(tmp_path):
    nvcc = shutil.which(os.environ.get("NVCC", "nvcc"))
    if not nvcc:
        pytest.skip("CUDA compiler required for internal digit oracle")
    source = Path(__file__).with_name("ozaki_digits.cu")
    root = source.parents[1]
    exe = tmp_path / "ozaki_digits"
    subprocess.run([nvcc, "-std=c++20", "-O3", "-arch=native", "--extended-lambda", "-Xcompiler", "-fopenmp",
                    f"-I{root / 'include'}", f"-I{root / 'src'}", str(source), str(lib_path().resolve()),
                    "-lcublas", "-o", str(exe)], check=True)
    subprocess.run([exe], check=True, env={**os.environ, "LOUPDFT_OZAKI": "1"})
