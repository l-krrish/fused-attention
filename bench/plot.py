"""Plot benchmark CSVs from bench_attention.py.

For each CSV, writes <name>_latency.png and <name>_memory.png next to it.

    python bench/plot.py results/bench_bf16_causal_*.csv
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# Fixed color per implementation, so the same line is the same color in every plot.
COLORS = {"fused": "#257de0", "sdpa": "#f47230", "naive": "#00b894", "fused_noskip": "#f2a600",
          "naive_lowp": "#ee7fac", "fused_cuda": "#008a17",
          "fused_fp8": "#6a4ce2", "fused_fp8_pv": "#ec4647"}
LABELS = {
    "fused": "Fused (this kernel)",
    "sdpa": "PyTorch SDPA",
    "naive": "Naive (fp32 matmuls)",
    "naive_lowp": "Naive (fp16/bf16 matmuls)",
    "fused_cuda": "Fused, CUDA C++",
    "fused_fp8": "Fused FP8 (Q·Kᵀ in FP8)",
    "fused_fp8_pv": "Fused FP8 (both matmuls)",
    "fused_noskip": "Fused, no tile skipping",
}
MARKERS = {"fused": "o", "sdpa": "s", "naive": "^", "fused_noskip": "D", "naive_lowp": "v", "fused_cuda": "P", "fused_fp8": "X", "fused_fp8_pv": "*"}
TEXT, GRID = "#3d3d3d", "#e5e5e5"


def style(ax, ylabel):
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Sequence length", color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.tick_params(colors=TEXT, labelsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b0b0b0")


def plot(df, column, ylabel, title, path, skip=()):
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    for impl in COLORS:
        if impl in skip:
            continue
        d = df[(df.impl == impl) & df[column].notna() & (df[column] != float("inf"))]
        if d.empty:
            continue
        ax.plot(d.seq_len, d[column], color=COLORS[impl], marker=MARKERS[impl],
                markersize=6, linewidth=2, label=LABELS[impl],
                # dashed, so it stays visible where it overlaps the fused line
                linestyle="--" if impl == "sdpa" else "-", zorder=3 if impl == "fused" else 2)
        oom = df[(df.impl == impl) & (df[column] == float("inf"))]
        if not oom.empty:
            ax.annotate("out of memory", (d.seq_len.iloc[-1], d[column].iloc[-1]),
                        textcoords="offset points", xytext=(6, -14), fontsize=8, color=COLORS[impl])
    style(ax, ylabel)
    ax.set_xticks(sorted(df.seq_len.unique()))
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda x, _: f"{int(x) // 1024}k" if x >= 1024 else str(int(x))))
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csvs", nargs="+", type=Path)
    args = p.parse_args()
    for csv_path in args.csvs:
        df = pd.read_csv(csv_path)
        df["ms"] = pd.to_numeric(df["ms"], errors="coerce")
        df["peak_mib"] = pd.to_numeric(df["peak_mib"], errors="coerce")
        r = df.iloc[0]
        mode = "causal" if str(r.causal) == "True" else "full"
        gpu = str(r["gpu"]).replace("NVIDIA ", "").replace(" Server Edition", "")
        subtitle = (f"{gpu} · {r['dtype']} · {mode} · "
                    f"batch {r.batch}, {r.heads} heads, head dim {r.head_dim}")
        stem = csv_path.with_suffix("")
        plot(df, "ms", "Latency (ms, log scale)", f"Attention latency\n{subtitle}",
             f"{stem}_latency.png")
        plot(df, "peak_mib", "Extra peak memory (MiB, log scale)",
             f"Attention memory\n{subtitle}", f"{stem}_memory.png",
             skip=("fused_noskip",))  # same memory as fused


if __name__ == "__main__":
    main()
