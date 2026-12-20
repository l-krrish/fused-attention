"""Find the longest sequence each implementation runs before running out of GPU memory.

Doubles the sequence length until an implementation fails, then reports the last
length that worked and its peak memory. Writes results/max_seq_len_<dtype>_<time>.csv.

    python bench/max_seq_len.py --dtype bf16
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F

from fattn import fused_attention, make_qkv, naive_attention

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}

IMPLS = {
    "naive": lambda q, k, v: naive_attention(q, k, v),
    "naive_lowp": lambda q, k, v: naive_attention(q, k, v, upcast=False),
    # Fixed tiling: autotuning at very long sequences would take minutes per length.
    "fused": lambda q, k, v: fused_attention(q, k, v, autotune=False),
    "sdpa": lambda q, k, v: F.scaled_dot_product_attention(q, k, v),
}


def try_run(fn, batch, heads, n, head_dim, dtype):
    """Return peak MiB used by one call, or None if it runs out of memory."""
    torch.cuda.empty_cache()
    try:
        q, k, v = make_qkv(batch, heads, n, head_dim, dtype=dtype)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        fn(q, k, v)
        torch.cuda.synchronize()
        return (torch.cuda.max_memory_allocated() - base) / 2**20
    except torch.OutOfMemoryError:
        return None
    finally:
        q = k = v = None
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--dtype", choices=DTYPES, default="bf16")
    p.add_argument("--start", type=int, default=1024)
    p.add_argument("--limit", type=int, default=1 << 18, help="stop doubling here (fused keeps working long past naive)")
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()

    dtype = DTYPES[args.dtype]
    gpu = torch.cuda.get_device_name()
    rows = []
    for name, fn in IMPLS.items():
        n, best, best_mib = args.start, None, None
        while n <= args.limit:
            mib = try_run(fn, args.batch, args.heads, n, args.head_dim, dtype)
            if mib is None:
                break
            best, best_mib = n, mib
            n *= 2
        hit_limit = n > args.limit
        if best is None:
            print(f"{name:6s} out of memory already at N = {args.start}")
        else:
            print(f"{name:6s} max N = {best} ({best_mib:.0f} MiB extra)"
                  + (" [hit --limit, may go further]" if hit_limit else ""))
        rows.append(dict(gpu=gpu, impl=name, dtype=args.dtype, batch=args.batch,
                         heads=args.heads, head_dim=args.head_dim, max_seq_len=best,
                         peak_mib_at_max=best_mib, hit_limit=hit_limit))

    args.out.mkdir(exist_ok=True)
    path = args.out / f"max_seq_len_{args.dtype}_{datetime.now():%Y%m%d-%H%M%S}.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
