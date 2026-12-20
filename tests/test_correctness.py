"""Correctness tests against PyTorch SDPA.

On a GPU:              pytest -q
Without a GPU (slow):  TRITON_INTERPRET=1 pytest -q   (fp32 and short sequences only)
"""

import os

import pytest
import torch
import torch.nn.functional as F

from fattn import fused_attention, make_qkv, naive_attention

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
if torch.cuda.is_available() and not INTERPRET:
    DEVICE = "cuda"
elif INTERPRET:
    DEVICE = "cpu"
else:
    DEVICE = None

pytestmark = pytest.mark.skipif(
    DEVICE is None, reason="needs a CUDA GPU, or TRITON_INTERPRET=1 to run on CPU"
)

if DEVICE == "cpu":
    SEQ_LENS = [1, 37, 128, 257]
    DTYPES = [torch.float32]
else:
    SEQ_LENS = [1, 37, 128, 512, 1024, 4096]
    DTYPES = [torch.float32, torch.float16, torch.bfloat16]
HEAD_DIMS = [64, 128]
TOL = {torch.float32: 1e-4, torch.float16: 1e-2, torch.bfloat16: 2e-2}


def reference(q, k, v, causal):
    return F.scaled_dot_product_attention(q, k, v, is_causal=causal)


def qkv(seq_len, head_dim, dtype):
    return make_qkv(2, 4, seq_len, head_dim, dtype=dtype, device=DEVICE)


@pytest.mark.parametrize("seq_len", SEQ_LENS)
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
def test_naive_matches_sdpa(seq_len, head_dim, causal, dtype):
    q, k, v = qkv(seq_len, head_dim, dtype)
    torch.testing.assert_close(
        naive_attention(q, k, v, causal=causal),
        reference(q, k, v, causal),
        atol=TOL[dtype],
        rtol=TOL[dtype],
    )


@pytest.mark.parametrize("seq_len", SEQ_LENS)
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
def test_fused_matches_sdpa(seq_len, head_dim, causal, dtype):
    q, k, v = qkv(seq_len, head_dim, dtype)
    torch.testing.assert_close(
        fused_attention(q, k, v, causal=causal),
        reference(q, k, v, causal),
        atol=TOL[dtype],
        rtol=TOL[dtype],
    )


def test_fused_non_contiguous():
    """Inputs in (batch, seq, heads, dim) memory layout, viewed as (batch, heads, seq, dim)."""
    q, k, v = (
        torch.randn(2, 96, 4, 64, device=DEVICE).transpose(1, 2) for _ in range(3)
    )
    torch.testing.assert_close(
        fused_attention(q, k, v), reference(q, k, v, False), atol=1e-4, rtol=1e-4
    )


@pytest.mark.parametrize("seq_len", [37, 257])
def test_causal_without_tile_skipping(seq_len):
    """Masking alone (no tile skipping) must give the same answer."""
    q, k, v = qkv(seq_len, 64, torch.float32)
    torch.testing.assert_close(
        fused_attention(q, k, v, causal=True, skip_masked=False),
        reference(q, k, v, True),
        atol=1e-4,
        rtol=1e-4,
    )


@pytest.mark.parametrize("seq_len", SEQ_LENS)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
def test_naive_low_precision_matches_sdpa(seq_len, causal, dtype):
    """Naive attention computed in the input dtype (tensor-core matmuls on GPU)."""
    q, k, v = qkv(seq_len, 64, dtype)
    torch.testing.assert_close(
        naive_attention(q, k, v, causal=causal, upcast=False),
        reference(q, k, v, causal),
        atol=TOL[dtype],
        rtol=TOL[dtype],
    )
