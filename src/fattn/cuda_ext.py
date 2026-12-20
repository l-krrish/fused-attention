"""Python entry point for the CUDA C++ kernel in csrc/attn_fwd.cu.

On first use the kernel is compiled with nvcc into build/libfattn_cuda_sm<XY>.so
(rebuilt when the .cu file changes) and loaded with ctypes. The library has no
PyTorch dependency and links the CUDA runtime statically, so any nvcc that supports
the GPU works (CUDA 12.8+ for Blackwell sm_120), whatever CUDA version PyTorch uses.

nvcc is looked up in $CUDA_HOME/bin, on PATH, in /usr/local/cuda/bin, and finally in
a pip-installed toolkit inside the current Python environment (scripts/install_nvcc.sh).
"""

import ctypes
import math
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "csrc" / "attn_fwd.cu"
BUILD = ROOT / "build"
DTYPE_CODE = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}


def _pip_nvcc_candidates():
    try:
        import nvidia  # namespace package from the nvidia-* pip wheels
    except ImportError:
        return []
    return [Path(p) / sub / "bin" / "nvcc" for p in nvidia.__path__ for sub in ("cu13", "cuda_nvcc")]


def find_nvcc() -> str | None:
    """Path to nvcc, or None if there is none."""
    candidates = []
    if os.environ.get("CUDA_HOME"):
        candidates.append(Path(os.environ["CUDA_HOME"]) / "bin" / "nvcc")
    if shutil.which("nvcc"):
        candidates.append(Path(shutil.which("nvcc")))
    candidates.append(Path("/usr/local/cuda/bin/nvcc"))
    candidates += _pip_nvcc_candidates()
    for c in candidates:
        if c.exists():
            return str(c)
    return None


def available() -> bool:
    """True if the CUDA C++ kernel can be built and run here."""
    return torch.cuda.is_available() and find_nvcc() is not None


@lru_cache(maxsize=None)
def _lib(major: int, minor: int) -> ctypes.CDLL:
    arch = f"{major}{minor}"
    BUILD.mkdir(exist_ok=True)
    so = BUILD / f"libfattn_cuda_sm{arch}.so"
    if not so.exists() or so.stat().st_mtime < SRC.stat().st_mtime:
        nvcc = find_nvcc()
        if nvcc is None:
            raise RuntimeError(
                "nvcc not found: try `module load cuda`, set CUDA_HOME, "
                "or run scripts/install_nvcc.sh")
        cmd = [
            nvcc, "-O3", "-lineinfo", "-std=c++17", "-shared",
            "-Xcompiler", "-fPIC", "-cudart", "static",
            f"-gencode=arch=compute_{arch},code=sm_{arch}",
            str(SRC), "-o", str(so),
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so))
    lib.fattn_fwd.restype = ctypes.c_int
    lib.fattn_fwd.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,  # q k v o
        ctypes.c_int,                                                        # dtype
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,              # B H N D
        ctypes.POINTER(ctypes.c_int64),                                      # strides
        ctypes.c_float, ctypes.c_int, ctypes.c_void_p,                       # scale causal stream
    ]
    lib.fattn_error_string.restype = ctypes.c_char_p
    lib.fattn_error_string.argtypes = [ctypes.c_int]
    return lib


def fused_attention_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
    sm_scale: float | None = None,
) -> torch.Tensor:
    """Fused attention forward in CUDA C++. Same interface as fused_attention."""
    assert q.is_cuda and k.is_cuda and v.is_cuda, "inputs must be CUDA tensors"
    assert q.shape == k.shape == v.shape, "self-attention only: q, k, v must match"
    assert q.dtype == k.dtype == v.dtype and q.dtype in DTYPE_CODE
    batch, heads, n_ctx, head_dim = q.shape
    assert head_dim in (32, 64, 128), "head_dim must be 32, 64 or 128"
    assert q.numel() < 2**31, "tensor too large for 32-bit indexing"
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)

    with torch.cuda.device(q.device):
        lib = _lib(*torch.cuda.get_device_capability(q.device))
        o = torch.empty_like(q)
        strides = (ctypes.c_int64 * 16)(*q.stride(), *k.stride(), *v.stride(), *o.stride())
        err = lib.fattn_fwd(
            q.data_ptr(), k.data_ptr(), v.data_ptr(), o.data_ptr(), DTYPE_CODE[q.dtype],
            batch, heads, n_ctx, head_dim, strides, sm_scale, int(causal),
            torch.cuda.current_stream(q.device).cuda_stream,
        )
    if err:
        raise RuntimeError(f"fattn CUDA kernel failed: {lib.fattn_error_string(err).decode()}")
    return o
