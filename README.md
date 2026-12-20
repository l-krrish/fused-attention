# Fused Attention Kernel

A FlashAttention-style fused attention forward kernel, written in Triton (with a CUDA C++ port planned), benchmarked against a naive PyTorch baseline and PyTorch's `scaled_dot_product_attention` (SDPA).

> **Status: work in progress.** The fused Triton forward kernel (online softmax, causal masking with tile skipping) passes the correctness suite in Triton's CPU interpreter. GPU validation and benchmarks on the RTX PRO 6000 Blackwell are next. Every number in this README will come from a real run; there are no projected results.

## Why

Standard attention computes `softmax(QKᵀ / √d) · V` by building the full **N × N** score matrix in GPU global memory. Writing it out and reading it back costs O(N²) memory and bandwidth, so at long sequence lengths attention is limited by memory traffic rather than by arithmetic.

A fused kernel never stores that matrix:

1. Each program loads one **tile of Q** into on-chip memory (SRAM/registers).
2. It loops over **tiles of K and V**, computing a block of scores at a time.
3. It keeps a **running max and running sum** per row (*online softmax*), rescaling its partial output whenever a new tile changes the max.
4. Only the final output (N × d) is written back to global memory.

This reduces extra memory from O(N²) to O(N) and removes most of the global-memory round trips.

## Hardware

| | |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell (sm_120) |
| Access | University compute cluster (Slurm) |
| Precisions tested | fp32, fp16, bf16 (fp32 accumulation) |

Blackwell needs a recent stack: a PyTorch build for **CUDA 12.8 or newer** and a matching Triton. Run `python scripts/env_check.py` on the node before anything else.

## Repository layout

```
src/fattn/
  naive.py         # reference attention that builds the full N×N matrix (baseline)
  triton_fwd.py    # fused Triton forward kernel
  utils.py         # input generation, FLOP counting
tests/
  test_correctness.py   # compares every implementation with PyTorch SDPA
bench/
  bench_attention.py    # latency, TFLOP/s and peak memory → results/*.csv
  max_seq_len.py        # longest sequence each implementation fits in memory
  plot.py               # latency and memory plots from the CSVs
scripts/
  env_check.py          # prints GPU, compute capability, torch/triton/CUDA versions
  slurm/bench.sbatch    # cluster job for tests and benchmarks
csrc/                   # CUDA C++ port (stretch goal)
results/                # benchmark CSVs and plots
```

## Quick start

```bash
pip install -r requirements.txt
pip install -e .

python scripts/env_check.py          # verify GPU and versions
pytest -q                            # correctness tests (GPU)
TRITON_INTERPRET=1 pytest -q         # same tests on CPU, no GPU needed (fp32, short sequences)
python bench/bench_attention.py --dtype bf16 --causal   # benchmarks → results/
python bench/max_seq_len.py --dtype bf16                # memory limit sweep
python bench/plot.py results/bench_*.csv                # plots
```

On the cluster:

```bash
sbatch scripts/slurm/bench.sbatch
```

## Roadmap

- [x] Repo skeleton, naive baseline, test and benchmark harnesses
- [x] Triton forward kernel: tiled Q/K/V with online softmax
- [x] Causal masking, skipping fully masked K/V tiles
- [x] Correctness vs. SDPA in the Triton CPU interpreter (fp32, odd sequence lengths, non-contiguous inputs)
- [ ] Correctness on the GPU across sequence lengths up to 4096, head dims 64/128, fp32/fp16/bf16
- [ ] fp16 / bf16 inputs with fp32 accumulation
- [x] Autotuning of block sizes, `num_warps` and pipeline stages (10 candidate tilings)
- [x] Switch to run causal attention without tile skipping, to measure what skipping saves
- [ ] Benchmarks: naive vs. this kernel vs. PyTorch SDPA
- [ ] Profiling notes (PyTorch profiler / Nsight Compute)
- [ ] Stretch: CUDA C++ port of the core kernel
- [ ] Stretch: FP8 inputs on Blackwell

## Results

_To be filled in from runs on the RTX PRO 6000 Blackwell._

| Seq len | Causal | dtype | Naive (ms) | Fused (ms) | SDPA (ms) | Fused TFLOP/s | Peak mem naive → fused |
|---|---|---|---|---|---|---|---|
| | | | | | | | |

## References

- Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* (2022)
- Dao, *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning* (2023)
- Milakov & Gimelshein, *Online normalizer calculation for softmax* (2018)
- Triton tutorials: fused softmax, matrix multiplication, fused attention

## License

MIT
