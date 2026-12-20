"""FP8 (e4m3) path of the Triton kernel.

Two checks: (1) against SDPA run on the same quantized-then-dequantized inputs, which
isolates the kernel's own error from the unavoidable cost of 8-bit inputs; (2) a
bound on the total error against exact attention.

On a GPU:              pytest -q tests/test_fp8.py
Without a GPU (slow):  TRITON_INTERPRET=1 pytest -q tests/test_fp8.py
"""

import os

import pytest
import torch
import torch.nn.functional as F

from fattn import fused_attention_fp8, make_qkv, quantize_fp8

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
if torch.cuda.is_available() and not INTERPRET:
    DEVICE, DTYPE = "cuda", torch.bfloat16
    # FP8 tensor cores need sm_89 (Ada) or newer.
    FP8_OK = torch.cuda.get_device_capability() >= (8, 9)
elif INTERPRET:
    DEVICE, DTYPE, FP8_OK = "cpu", torch.float16, True  # interpreter mishandles bf16
else:
    DEVICE, DTYPE, FP8_OK = None, None, False

pytestmark = pytest.mark.skipif(
    DEVICE is None or not FP8_OK, reason="needs an sm_89+ GPU, or TRITON_INTERPRET=1"
)

SEQ_LENS = [37, 200] if DEVICE == "cpu" else [37, 512, 2048]


def rel_l2(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


@pytest.mark.parametrize("seq_len", SEQ_LENS)
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
def test_fp8_matches_dequantized_reference(seq_len, head_dim, causal):
    q, k, v = make_qkv(1, 2, seq_len, head_dim, dtype=DTYPE, device=DEVICE)
    deq = [x8.float() * s for x8, s in map(quantize_fp8, (q, k, v))]
    ref = F.scaled_dot_product_attention(*deq, is_causal=causal)
    out = fused_attention_fp8(q, k, v, causal=causal)
    assert out.dtype == DTYPE
    assert rel_l2(out, ref) < 1e-2


@pytest.mark.parametrize("seq_len", SEQ_LENS)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("pv_fp8, bound", [(False, 0.07), (True, 0.12)])
def test_fp8_total_error_is_bounded(seq_len, causal, pv_fp8, bound):
    q, k, v = make_qkv(1, 2, seq_len, 64, dtype=DTYPE, device=DEVICE)
    exact = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=causal)
    out = fused_attention_fp8(q, k, v, causal=causal, pv_fp8=pv_fp8)
    assert rel_l2(out, exact) < bound
