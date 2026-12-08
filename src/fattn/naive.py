"""Naive attention baseline.

Builds the full N x N score matrix in global memory. This is the
memory-hungry reference the fused kernel is measured against.
"""

import math

import torch


def naive_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
    sm_scale: float | None = None,
) -> torch.Tensor:
    """Compute softmax(Q K^T * scale) V.

    Args:
        q, k, v: tensors of shape (batch, heads, seq_len, head_dim).
        causal: if True, position i attends only to positions <= i.
        sm_scale: softmax scale; defaults to 1 / sqrt(head_dim).

    Returns:
        Tensor of shape (batch, heads, seq_len, head_dim), same dtype as q.
    """
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.shape[-1])

    # Compute in fp32 for a stable reference, then cast back.
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * sm_scale  # (B, H, N, N)

    if causal:
        n_q, n_k = scores.shape[-2], scores.shape[-1]
        mask = torch.ones(n_q, n_k, dtype=torch.bool, device=q.device).triu(1)
        scores = scores.masked_fill(mask, float("-inf"))

    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v.float())
    return out.to(q.dtype)
