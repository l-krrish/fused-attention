"""Benchmark naive attention, the fused kernel and PyTorch SDPA.

Measures median latency, TFLOP/s and peak memory, and writes a CSV to results/.

    python bench/bench_attention.py --dtype fp16 --causal
"""

import argparse
import csv
import platform
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from triton.testing import do_bench

from fattn import (
    attention_flops,
    best_config,
    fused_attention,
    fused_attention_fp8_quantized,
    make_qkv,
    naive_attention,
    quantize_fp8,
)
from fattn import cuda_ext
from fattn.cuda_ext import fused_attention_cuda

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}

IMPLS = {
    "naive": lambda q, k, v, c: naive_attention(q, k, v, causal=c),
    # Same unfused algorithm, but matmuls in the input dtype (tensor cores).
    "naive_lowp": lambda q, k, v, c: naive_attention(q, k, v, causal=c, upcast=False),
    "fused": lambda q, k, v, c: fused_attention(q, k, v, causal=c),
    "sdpa": lambda q, k, v, c: F.scaled_dot_product_attention(q, k, v, is_causal=c),
    # Hand-written CUDA C++ version of the same algorithm (CUDA cores, no tensor cores).
    "fused_cuda": lambda q, k, v, c: fused_attention_cuda(q, k, v, causal=c),
    # Causal only: same kernel, but computes every K/V tile and masks instead of skipping.
    "fused_noskip": lambda q, k, v, c: fused_attention(q, k, v, causal=c, skip_masked=False),
}


def measure(fn, q, k, v, causal):
    """Return (median ms, peak MiB above the inputs), or (None, None) if it fails."""
    try:
        fn(q, k, v, causal)  # warm-up / compile
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        fn(q, k, v, causal)
        torch.cuda.synchronize()
        peak_mib = (torch.cuda.max_memory_allocated() - base) / 2**20
        ms = do_bench(lambda: fn(q, k, v, causal))
        return ms, peak_mib
    except NotImplementedError:
        return None, None
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return float("inf"), float("inf")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--seq-lens", type=int, nargs="+", default=[512, 1024, 2048, 4096, 8192, 16384])
    p.add_argument("--dtype", choices=DTYPES, default="fp16")
    p.add_argument("--causal", action="store_true")
    p.add_argument("--fp8", action="store_true",
                   help="also time the FP8 kernel (needs an sm_89+ GPU)")
    p.add_argument("--only", nargs="+", help="only these implementations")
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()

    dtype = DTYPES[args.dtype]
    gpu = torch.cuda.get_device_name()
    args.out.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    tag = "_fp8" if args.fp8 else ""
    path = args.out / f"bench_{args.dtype}_{'causal' if args.causal else 'full'}{tag}_{stamp}.csv"

    rows = []
    for n in args.seq_lens:
        q, k, v = make_qkv(args.batch, args.heads, n, args.head_dim, dtype=dtype)
        flops = attention_flops(args.batch, args.heads, n, args.head_dim, args.causal)
        impls = dict(IMPLS)
        if args.fp8:
            # Inputs quantized once, outside the timed region (as with an FP8 KV cache).
            q8 = [quantize_fp8(x) for x in (q, k, v)]
            (a, sa), (b, sb), (c8, sc) = q8
            impls["fused_fp8"] = lambda q_, k_, v_, c: fused_attention_fp8_quantized(
                a, b, c8, sa, sb, sc, causal=c, out_dtype=dtype)
            impls["fused_fp8_pv"] = lambda q_, k_, v_, c: fused_attention_fp8_quantized(
                a, b, c8, sa, sb, sc, causal=c, out_dtype=dtype, pv_fp8=True)
        for name, fn in impls.items():
            if name == "fused_noskip" and not args.causal:
                continue
            if name == "naive_lowp" and dtype == torch.float32:
                continue
            if args.only and name not in args.only:
                continue
            if name == "fused_cuda" and not cuda_ext.available():
                print("skipping fused_cuda: nvcc not found (see scripts/install_nvcc.sh)")
                continue
            ms, mib = measure(fn, q, k, v, args.causal)
            cfg = str(best_config()) if name.startswith("fused") and name != "fused_cuda" and ms else ""
            tflops = flops / (ms * 1e-3) / 1e12 if ms and ms != float("inf") else None
            rows.append(dict(
                gpu=gpu, impl=name, seq_len=n, batch=args.batch, heads=args.heads,
                head_dim=args.head_dim, dtype=args.dtype, causal=args.causal,
                ms=ms, tflops=tflops, peak_mib=mib, config=cfg,
            ))
            ms_s = "n/a" if ms is None else ("OOM" if ms == float("inf") else f"{ms:8.3f} ms")
            tf_s = f"{tflops:7.1f} TFLOP/s" if tflops else ""
            print(f"N={n:6d}  {name:12s} {ms_s:>12s}  {tf_s}")
        del q, k, v
        torch.cuda.empty_cache()

    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"\n{gpu} | torch {torch.__version__} | {platform.node()}\nwrote {path}")


if __name__ == "__main__":
    main()
