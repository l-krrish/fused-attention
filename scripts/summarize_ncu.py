"""Summarize Nsight Compute CSVs from scripts/slurm/profile.sbatch.

For each implementation: total GPU time and the time-weighted share of peak compute
(SM) and memory throughput, plus bytes moved to and from DRAM where the GPU exposes
those counters. Also a per-kernel breakdown. That shows whether each one is
memory-bound or compute-bound.

    python scripts/summarize_ncu.py results/ncu_naive_N4096.csv results/ncu_fused_N4096.csv
"""

import csv
import io
import sys
from pathlib import Path

TIME = "gpu__time_duration.sum"
READ = "dram__bytes_read.sum"
WRITE = "dram__bytes_write.sum"
SM = "sm__throughput.avg.pct_of_peak_sustained_elapsed"
MEM = "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"


def number(s):
    return float(str(s).replace(",", "")) if s not in ("", None) else 0.0


def load(path):
    """Rows of the ncu --csv --page raw output (skipping ncu's own log lines)."""
    text = Path(path).read_text()
    start = text.find('"ID"')
    if start < 0:
        raise SystemExit(f"{path}: no ncu CSV table found (did ncu fail? check the log)")
    rows = list(csv.reader(io.StringIO(text[start:])))
    header, rows = rows[0], rows[1:]
    if rows and rows[0] and rows[0][0] == "":  # units row
        rows = rows[1:]
    return [dict(zip(header, r)) for r in rows if len(r) == len(header)]


def short_name(name):
    """Readable kernel name: 'cutlass_80_simt_sgemm...', 'cunn_SoftMaxForward', ..."""
    for key in ("simt_sgemm", "SoftMax", "MulFunctor", "bfloat16_copy", "direct_copy", "_attn_fwd"):
        if key in name:
            return {"simt_sgemm": "fp32 GEMM (CUDA cores)", "SoftMax": "softmax",
                    "MulFunctor": "scale (elementwise)", "bfloat16_copy": "cast to bf16",
                    "direct_copy": "cast to fp32", "_attn_fwd": "fused attention"}[key]
    return name[:40]


def summarize(path):
    kernels = load(path)
    t = sum(number(k[TIME]) for k in kernels)  # ns (--print-units base)
    sm = sum(number(k[SM]) * number(k[TIME]) for k in kernels) / t
    mem = sum(number(k[MEM]) * number(k[TIME]) for k in kernels) / t
    row = dict(
        file=Path(path).stem,
        kernels=len(kernels),
        time_ms=round(t / 1e6, 3),
        compute_pct_of_peak=round(sm, 1),
        memory_pct_of_peak=round(mem, 1),
        bound="memory" if mem > sm else "compute",
    )
    # DRAM byte counters are not exposed under these names on every GPU (e.g. GDDR7 parts).
    if kernels and READ in kernels[0] and WRITE in kernels[0]:
        rd = sum(number(k[READ]) for k in kernels)
        wr = sum(number(k[WRITE]) for k in kernels)
        row.update(dram_read_gb=round(rd / 1e9, 2), dram_write_gb=round(wr / 1e9, 2),
                   dram_gb_per_s=round((rd + wr) / t, 1))  # bytes/ns == GB/s
    per_kernel = [
        dict(file=Path(path).stem, kernel=short_name(k["Kernel Name"]),
             time_us=round(number(k[TIME]) / 1e3, 1),
             share_pct=round(100 * number(k[TIME]) / t, 1),
             compute_pct_of_peak=round(number(k[SM]), 1),
             memory_pct_of_peak=round(number(k[MEM]), 1))
        for k in kernels
    ]
    return row, per_kernel


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    results = [summarize(p) for p in sys.argv[1:]]
    rows = [r for r, _ in results]
    kernels = [k for _, ks in results for k in ks]
    for k in kernels:
        print(f"{k['file']:22s} {k['kernel']:26s} {k['time_us']:9.1f} us {k['share_pct']:5.1f}%  "
              f"compute {k['compute_pct_of_peak']:5.1f}%  memory {k['memory_pct_of_peak']:5.1f}%")
    for r in rows:
        print(r)
    for name, data in (("ncu_summary.csv", rows), ("ncu_kernels.csv", kernels)):
        out = Path("results") / name
        fields = list(dict.fromkeys(f for d in data for f in d))
        with out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(data)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
