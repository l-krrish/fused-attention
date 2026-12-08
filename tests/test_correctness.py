import pytest
import torch
import torch.nn.functional as F

from fattn import fused_attention, make_qkv, naive_attention

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

SEQ_LENS = [128, 512, 1024, 4096]
HEAD_DIMS = [64, 128]
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
TOL = {torch.float32: 1e-4, torch.float16: 1e-2, torch.bfloat16: 2e-2}


def reference(q, k, v, causal):
    return F.scaled_dot_product_attention(q, k, v, is_causal=causal)


@pytest.mark.parametrize("seq_len", SEQ_LENS)
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
def test_naive_matches_sdpa(seq_len, head_dim, causal, dtype):
    q, k, v = make_qkv(2, 4, seq_len, head_dim, dtype=dtype)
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
    q, k, v = make_qkv(2, 4, seq_len, head_dim, dtype=dtype)
    try:
        out = fused_attention(q, k, v, causal=causal)
    except NotImplementedError:
        pytest.xfail("fused kernel not implemented yet")
    torch.testing.assert_close(
        out, reference(q, k, v, causal), atol=TOL[dtype], rtol=TOL[dtype]
    )
