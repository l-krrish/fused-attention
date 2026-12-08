import torch


def make_qkv(
    batch: int,
    heads: int,
    seq_len: int,
    head_dim: int,
    dtype: torch.dtype = torch.float16,
    device: str = "cuda",
    seed: int = 0,
):
    """Random Q, K, V of shape (batch, heads, seq_len, head_dim)."""
    g = torch.Generator(device=device).manual_seed(seed)
    shape = (batch, heads, seq_len, head_dim)
    return tuple(
        torch.randn(shape, generator=g, device=device, dtype=dtype) for _ in range(3)
    )


def attention_flops(batch: int, heads: int, seq_len: int, head_dim: int, causal: bool) -> float:
    """Forward FLOPs: two matmuls (QK^T and PV), each 2*N*N*d per head.

    Causal attention does roughly half the work.
    """
    flops = 4.0 * batch * heads * seq_len * seq_len * head_dim
    return flops / 2 if causal else flops
