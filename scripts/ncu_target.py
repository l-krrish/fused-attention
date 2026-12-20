"""One attention call for Nsight Compute to profile.

Warms up first, then runs a single call inside a CUDA profiler range, so that
`ncu --profile-from-start off` captures only that call (not compilation, warm-up
or autotuning). The fused kernel uses a fixed tiling here (the one the autotuner
picked for most shapes on the RTX PRO 6000) so ncu does not profile tuning runs.

    ncu --profile-from-start off ... python scripts/ncu_target.py --impl fused
"""

import argparse

import torch

from fattn import fused_attention, make_qkv, naive_attention

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--impl", choices=["naive", "fused"], required=True)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--dtype", choices=DTYPES, default="bf16")
    p.add_argument("--causal", action="store_true")
    args = p.parse_args()

    q, k, v = make_qkv(args.batch, args.heads, args.seq_len, args.head_dim,
                       dtype=DTYPES[args.dtype])
    if args.impl == "naive":
        fn = lambda: naive_attention(q, k, v, causal=args.causal)  # noqa: E731
    else:
        fn = lambda: fused_attention(  # noqa: E731
            q, k, v, causal=args.causal, autotune=False,
            block_m=128, block_n=64, num_warps=8, num_stages=3)

    for _ in range(3):
        fn()
    torch.cuda.synchronize()

    torch.cuda.profiler.start()
    fn()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


if __name__ == "__main__":
    main()
