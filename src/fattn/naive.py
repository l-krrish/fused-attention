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
    upcast: bool = True,
) -> torch.Tensor:
    """Compute softmax(Q K^T * scale) V.

    Args:
        q, k, v: tensors of shape (batch, heads, seq_len, head_dim).
        causal: if True, position i attends only to positions <= i.
        sm_scale: softmax scale; defaults to 1 / sqrt(head_dim).
        upcast: if True (default), compute in fp32: an accurate reference, but its
            matmuls run on CUDA cores. If False, compute in the input dtype, so
            fp16/bf16 matmuls use tensor cores like the fused kernel does; the
            N x N matrix is still written to memory. This isolates what fusion saves.

    Returns:
        Tensor of shape (batch, heads, seq_len, head_dim), same dtype as q.
    """
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.shape[-1])

    if upcast:
        q, k, v_ = q.float(), k.float(), v.float()
    else:
        v_ = v
    scores = torch.matmul(q, k.transpose(-2, -1)) * sm_scale  # (B, H, N, N)

    if causal:
        n_q, n_k = scores.shape[-2], scores.shape[-1]
        mask = torch.ones(n_q, n_k, dtype=torch.bool, device=q.device).triu(1)
        scores = scores.masked_fill(mask, float("-inf"))

    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v_)
    return out.to(v.dtype)
