"""Kernel-level breakdown of naive vs. fused attention with the PyTorch profiler.

Shows which GPU kernels each implementation launches and how long each takes:
naive attention is several separate kernels (matmul, softmax, matmul, plus dtype
casts) that each read and write the N x N matrix; the fused version is one kernel.

    python scripts/profile_torch.py --seq-len 4096
Writes results/profile_torch_<impl>_N<seq_len>.txt.
"""

import argparse
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from fattn import fused_attention, make_qkv, naive_attention

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--dtype", choices=DTYPES, default="bf16")
    p.add_argument("--causal", action="store_true")
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()

    q, k, v = make_qkv(args.batch, args.heads, args.seq_len, args.head_dim,
                       dtype=DTYPES[args.dtype])
    impls = {
        "naive": lambda: naive_attention(q, k, v, causal=args.causal),
        "fused": lambda: fused_attention(q, k, v, causal=args.causal),
    }
    args.out.mkdir(exist_ok=True)

    for name, fn in impls.items():
        for _ in range(3):  # warm up, and let the autotuner settle before profiling
            fn()
        torch.cuda.synchronize()

        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(args.iters):
                fn()
            torch.cuda.synchronize()

        table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=15)
        header = (f"{name} | N={args.seq_len} {args.dtype} "
                  f"{'causal' if args.causal else 'full'} | "
                  f"{torch.cuda.get_device_name()} | {args.iters} iterations\n")
        path = args.out / f"profile_torch_{name}_N{args.seq_len}.txt"
        path.write_text(header + table)
        print(header + table)
        print(f"wrote {path}\n")


if __name__ == "__main__":
    main()
