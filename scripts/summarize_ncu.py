"""Summarize Nsight Compute CSVs from scripts/slurm/profile.sbatch.

For each implementation: total GPU time, bytes moved to and from DRAM (HBM/GDDR),
achieved DRAM bandwidth, and the time-weighted share of peak compute and memory
throughput. That shows whether each one is memory-bound or compute-bound.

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


def summarize(path):
    kernels = load(path)
    t = sum(number(k[TIME]) for k in kernels)  # ns (--print-units base)
    rd = sum(number(k[READ]) for k in kernels)
    wr = sum(number(k[WRITE]) for k in kernels)
    sm = sum(number(k[SM]) * number(k[TIME]) for k in kernels) / t
    mem = sum(number(k[MEM]) * number(k[TIME]) for k in kernels) / t
    return dict(
        file=Path(path).stem,
        kernels=len(kernels),
        time_ms=round(t / 1e6, 3),
        dram_read_gb=round(rd / 1e9, 2),
        dram_write_gb=round(wr / 1e9, 2),
        dram_gb_per_s=round((rd + wr) / t, 1),  # bytes/ns == GB/s
        compute_pct_of_peak=round(sm, 1),
        memory_pct_of_peak=round(mem, 1),
        bound="memory" if mem > sm else "compute",
    )


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    rows = [summarize(p) for p in sys.argv[1:]]
    for r in rows:
        print(r)
    out = Path("results/ncu_summary.csv")
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
