"""Fused attention forward kernel in Triton (work in progress).

Plan for the kernel:

    grid = (cdiv(N, BLOCK_M), batch * heads)

    for each program (one Q tile of BLOCK_M rows):
        load Q tile                                   # stays in SRAM
        m_i = -inf, l_i = 0, acc = 0                  # running max, running sum, output
        for each K/V tile of BLOCK_N columns:
            s     = Q @ K_tile^T * scale              # (BLOCK_M, BLOCK_N)
            (causal: mask s; skip tiles entirely above the diagonal)
            m_new = max(m_i, rowmax(s))
            p     = exp(s - m_new)
            alpha = exp(m_i - m_new)                  # rescale old state
            l_i   = l_i * alpha + rowsum(p)
            acc   = acc * alpha + p @ V_tile
            m_i   = m_new
        out = acc / l_i                               # write only (BLOCK_M, d) back
"""

import torch

# import triton
# import triton.language as tl


def fused_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
    sm_scale: float | None = None,
) -> torch.Tensor:
    """Fused attention forward. Same interface as naive_attention."""
    raise NotImplementedError("Triton kernel not implemented yet (Day 1 task).")
