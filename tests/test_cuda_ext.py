"""Correctness of the CUDA C++ kernel (csrc/attn_fwd.cu) against PyTorch SDPA.

Needs a GPU and nvcc; the kernel is compiled on first use.
"""

import os

import pytest
import torch
import torch.nn.functional as F

from fattn import make_qkv
from fattn import cuda_ext
from fattn.cuda_ext import fused_attention_cuda

pytestmark = pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") == "1" or not cuda_ext.available(),
    reason="needs a CUDA GPU and nvcc (see scripts/install_nvcc.sh)",
)

TOL = {torch.float32: 1e-4, torch.float16: 1e-2, torch.bfloat16: 2e-2}


@pytest.mark.parametrize("seq_len", [1, 37, 128, 513, 2048])
@pytest.mark.parametrize("head_dim", [32, 64, 128])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_cuda_matches_sdpa(seq_len, head_dim, causal, dtype):
    q, k, v = make_qkv(2, 3, seq_len, head_dim, dtype=dtype)
    torch.testing.assert_close(
        fused_attention_cuda(q, k, v, causal=causal),
        F.scaled_dot_product_attention(q, k, v, is_causal=causal),
        atol=TOL[dtype],
        rtol=TOL[dtype],
    )


def test_cuda_non_contiguous():
    q, k, v = (torch.randn(2, 96, 4, 64, device="cuda").transpose(1, 2) for _ in range(3))
    torch.testing.assert_close(
        fused_attention_cuda(q, k, v),
        F.scaled_dot_product_attention(q, k, v),
        atol=1e-4,
        rtol=1e-4,
    )
