#!/bin/bash
# Install a CUDA compiler into the active Python environment, for the CUDA C++ kernel.
# Only needed when the machine has no CUDA toolkit (no nvcc). src/fattn/cuda_ext.py
# finds it automatically. The kernel library does not link against PyTorch, so this
# CUDA 13 toolchain works even when PyTorch itself was built for CUDA 12.x; the GPU
# driver must support CUDA 13 (nvidia-smi shows the supported version).
set -euo pipefail
V=13.2.*
pip install "nvidia-cuda-nvcc==$V" "nvidia-nvvm==$V" "nvidia-cuda-crt==$V" \
            "nvidia-cuda-runtime==$V" "nvidia-cuda-cccl==$V"
python - <<'PY'
from fattn.cuda_ext import find_nvcc
import subprocess
nvcc = find_nvcc()
print("nvcc:", nvcc)
print(subprocess.run([nvcc, "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1])
PY
