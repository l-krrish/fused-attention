"""Fused attention forward kernel in Triton.

Each program handles one tile of BLOCK_M query rows for one (batch, head):

    load Q tile                                   # stays on-chip
    m_i = -inf, l_i = 0, acc = 0                  # running max, running sum, output
    for each K/V tile of BLOCK_N columns:
        s     = Q @ K_tile^T * scale              # (BLOCK_M, BLOCK_N), never written to HBM
        (causal: mask s; stop before tiles entirely above the diagonal)
        m_new = max(m_i, rowmax(s))
        p     = exp(s - m_new)
        alpha = exp(m_i - m_new)                  # rescale the old state
        l_i   = l_i * alpha + rowsum(p)
        acc   = acc * alpha + p @ V_tile
        m_i   = m_new
    out = acc / l_i                               # only (BLOCK_M, d) goes back to HBM

The softmax uses exp2 with log2(e) folded into the scale, which is cheaper on GPUs.
"""

import math
import os

import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634
INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"


@triton.jit
def _attn_fwd(
    Q, K, V, O,
    qk_scale,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_om, stride_od,
    H, N_CTX,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CAUSAL: tl.constexpr,
    SKIP_MASKED: tl.constexpr,
    IEEE: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)
    off_b = off_bh // H
    off_h = off_bh % H

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_base = Q + off_b * stride_qb + off_h * stride_qh
    k_base = K + off_b * stride_kb + off_h * stride_kh
    v_base = V + off_b * stride_vb + off_h * stride_vh
    o_base = O + off_b * stride_ob + off_h * stride_oh

    row_ok = offs_m[:, None] < N_CTX
    q = tl.load(q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
                mask=row_ok, other=0.0)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    # Causal: K/V tiles that start past this Q tile's last row are fully masked; skip them.
    if CAUSAL and SKIP_MASKED:
        hi = tl.minimum((start_m + 1) * BLOCK_M, N_CTX)
    else:
        hi = N_CTX

    for start_n in range(0, hi, BLOCK_N):
        cols = start_n + offs_n
        col_ok = cols[None, :] < N_CTX

        # K loaded transposed: (HEAD_DIM, BLOCK_N)
        k = tl.load(k_base + offs_d[:, None] * stride_kd + cols[None, :] * stride_kn,
                    mask=col_ok, other=0.0)
        if IEEE:
            s = tl.dot(q, k, input_precision="ieee")
        else:
            s = tl.dot(q, k)
        s = s * qk_scale

        mask = col_ok
        if CAUSAL:
            mask = mask & (offs_m[:, None] >= cols[None, :])
        s = tl.where(mask, s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.math.exp2(s - m_new[:, None])
        alpha = tl.math.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)

        v = tl.load(v_base + cols[:, None] * stride_vn + offs_d[None, :] * stride_vd,
                    mask=cols[:, None] < N_CTX, other=0.0)
        if IEEE:
            pv = tl.dot(p.to(v.dtype), v, input_precision="ieee")
        else:
            pv = tl.dot(p.to(v.dtype), v)
        acc = acc * alpha[:, None] + pv
        m_i = m_new

    acc = acc / l_i[:, None]
    tl.store(o_base + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od,
             acc.to(O.dtype.element_ty), mask=row_ok)


# Candidate tilings for autotuning. Configs that do not fit the GPU's shared memory
# or registers are skipped by Triton's autotuner.
_CONFIGS = [
    triton.Config({"BLOCK_M": bm, "BLOCK_N": bn}, num_warps=w, num_stages=st)
    for bm, bn, w, st in [
        (64, 32, 4, 2),
        (64, 64, 4, 2),
        (64, 64, 4, 3),
        (64, 64, 8, 4),
        (64, 128, 4, 3),
        (128, 32, 4, 2),
        (128, 64, 4, 3),
        (128, 64, 8, 3),
        (128, 64, 8, 4),
        (128, 128, 8, 3),
    ]
]

_attn_fwd_tuned = triton.autotune(
    configs=_CONFIGS,
    key=["N_CTX", "HEAD_DIM", "CAUSAL", "SKIP_MASKED", "IEEE"],
)(_attn_fwd)


def best_config():
    """Tiling chosen by the most recent autotuned call (None before the first one)."""
    return _attn_fwd_tuned.best_config


def fused_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
    sm_scale: float | None = None,
    autotune: bool = True,
    block_m: int = 64,
    block_n: int | None = None,
    num_warps: int = 4,
    num_stages: int = 2,
    skip_masked: bool = True,
) -> torch.Tensor:
    """Fused attention forward. Same interface as naive_attention.

    q, k, v: (batch, heads, seq_len, head_dim), same dtype, same seq_len.
    autotune: pick the tiling by timing the candidates on the first call for each
        shape. With autotune=False (and always in the CPU interpreter) the fixed
        block_m / block_n / num_warps / num_stages are used instead.
    skip_masked: with causal=True, skip K/V tiles that are fully masked. Turning it
        off still gives the right answer; it exists to measure what skipping saves.
    """
    assert q.shape == k.shape == v.shape, "self-attention only: q, k, v must match"
    assert q.dtype == k.dtype == v.dtype
    batch, heads, n_ctx, head_dim = q.shape
    assert head_dim in (16, 32, 64, 128), "head_dim must be 16, 32, 64 or 128"

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)

    o = torch.empty_like(q)
    args = (
        q, k, v, o,
        sm_scale * LOG2E,
        *q.stride(), *k.stride(), *v.stride(), *o.stride(),
        heads, n_ctx,
    )
    flags = dict(HEAD_DIM=head_dim, CAUSAL=causal, SKIP_MASKED=skip_masked,
                 IEEE=q.dtype == torch.float32)

    if autotune and not INTERPRET:
        grid = lambda meta: (triton.cdiv(n_ctx, meta["BLOCK_M"]), batch * heads)
        _attn_fwd_tuned[grid](*args, **flags)
    else:
        if block_n is None:
            # fp32 tiles are twice the size; keep shared memory in budget at d=128.
            block_n = 32 if (q.dtype == torch.float32 and head_dim == 128) else 64
        grid = (triton.cdiv(n_ctx, block_m), batch * heads)
        _attn_fwd[grid](*args, BLOCK_M=block_m, BLOCK_N=block_n,
                        num_warps=num_warps, num_stages=num_stages, **flags)
    return o
