# Fused Attention Kernel

A FlashAttention-style fused attention forward kernel, written in Triton (with a CUDA C++ port planned), benchmarked against a naive PyTorch baseline and PyTorch's `scaled_dot_product_attention` (SDPA).

> **Status:** the fused Triton forward kernel passes all 147 correctness tests on an RTX PRO 6000 Blackwell and is benchmarked below. Profiling notes and a CUDA C++ port are next. Every number here comes from a real run.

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
  triton_fwd.py    # fused Triton forward kernel, plus the FP8 path
  cuda_ext.py      # builds and calls the CUDA C++ kernel (ctypes)
  utils.py         # input generation, FLOP counting
tests/
  test_correctness.py   # Triton kernel and naive baselines vs. PyTorch SDPA
  test_cuda_ext.py      # CUDA C++ kernel vs. PyTorch SDPA
  test_fp8.py           # FP8 path: kernel error and total error bounds
bench/
  bench_attention.py    # latency, TFLOP/s and peak memory → results/*.csv
  max_seq_len.py        # longest sequence each implementation fits in memory
  plot.py               # latency and memory plots from the CSVs
scripts/
  env_check.py          # prints GPU, compute capability, torch/triton/CUDA versions
  profile_torch.py      # per-kernel time breakdown, naive vs. fused (PyTorch profiler)
  ncu_target.py         # one attention call for Nsight Compute to profile
  summarize_ncu.py      # DRAM traffic and compute- vs. memory-bound from ncu output
  slurm/bench.sbatch    # cluster job for tests and benchmarks
  slurm/profile.sbatch  # cluster job for profiling
csrc/attn_fwd.cu        # the same algorithm hand-written in CUDA C++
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
sbatch scripts/slurm/bench.sbatch     # tests, benchmarks, plots
sbatch scripts/slurm/profile.sbatch   # PyTorch profiler + Nsight Compute
```

## Roadmap

- [x] Repo skeleton, naive baseline, test and benchmark harnesses
- [x] Triton forward kernel: tiled Q/K/V with online softmax
- [x] Causal masking, skipping fully masked K/V tiles
- [x] Correctness vs. SDPA in the Triton CPU interpreter (fp32, odd sequence lengths, non-contiguous inputs)
- [x] Correctness on the GPU: 147 tests across sequence lengths up to 4096, head dims 64/128, fp32/fp16/bf16
- [x] fp16 / bf16 inputs with fp32 accumulation
- [x] Autotuning of block sizes, `num_warps` and pipeline stages (10 candidate tilings)
- [x] Switch to run causal attention without tile skipping, to measure what skipping saves
- [x] Benchmarks: naive vs. this kernel vs. PyTorch SDPA
- [x] Profiling notes (PyTorch profiler; Nsight Compute blocked on the cluster)
- [x] Naive baseline in fp16/bf16 (tensor-core matmuls), to isolate what fusion alone saves
- [x] CUDA C++ version of the kernel (warp-shuffle reductions, no register spills on sm_120)
- [x] FP8 (e4m3) path: per-tensor scales, Q·Kᵀ in FP8, P·V in fp16 or FP8
- [ ] GPU results for the three items above

## Results

NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120, 188 SMs, 95 GiB), PyTorch 2.11 (CUDA 12.8), Triton 3.6. Batch 4, 16 heads, head dim 128. Median latency from `triton.testing.do_bench`, one run per configuration. Raw data in [`results/`](results/).

### bf16, causal

| Seq len | Naive (ms) | Fused (ms) | SDPA (ms) | Fused TFLOP/s | Speedup vs naive | Fused vs SDPA | Peak memory, naive → fused |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 0.472 | 0.049 | 0.058 | 87 | 9.5× | 1.17× faster | 160 → 8 MiB |
| 1,024 | 2.60 | 0.104 | 0.114 | 166 | 25× | 1.10× faster | 577 → 16 MiB |
| 2,048 | 9.96 | 0.286 | 0.298 | 240 | 35× | 1.04× faster | 2,180 → 32 MiB |
| 4,096 | 38.9 | 0.933 | 0.944 | 295 | 42× | 1.01× faster | 8,464 → 64 MiB |
| 8,192 | 157.2 | 3.44 | 3.43 | 319 | 46× | 1.00× (tie) | 33,344 → 128 MiB |
| 16,384 | out of memory | 13.1 | 13.2 | 335 | — | 1.01× faster | — → 256 MiB |

### bf16, no mask

| Seq len | Naive (ms) | Fused (ms) | SDPA (ms) | Fused TFLOP/s | Speedup vs naive | Fused vs SDPA |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 0.410 | 0.057 | 0.069 | 150 | 7.2× | 1.21× faster |
| 2,048 | 7.04 | 0.451 | 0.481 | 305 | 16× | 1.07× faster |
| 8,192 | 107.6 | 6.31 | 6.42 | 349 | 17× | 1.02× faster |
| 16,384 | out of memory | 25.2 | 25.5 | 349 | — | 1.01× faster |

fp16 results are within about 2% of bf16 (see the CSVs).

### What the numbers show

- **Matches PyTorch SDPA.** From 4k tokens up, the kernel is within ±2% of SDPA in every configuration, and up to 1.21× faster at short sequences. Peak throughput is **349 TFLOP/s** (bf16, 16k tokens).
- **Memory goes from O(N²) to O(N).** At 8k tokens the naive version needs 33 GB of extra memory; the fused kernel needs 128 MiB, which is just the output tensor (**260× less**).
- **Longer sequences.** Naive attention runs out of memory above **8,192** tokens. The fused kernel and SDPA both still run at **262,144** tokens, the sweep's upper limit (`bench/max_seq_len.py`, bf16).
- **Causal tile skipping roughly halves the work.** Skipping fully masked K/V tiles makes causal attention **1.94× faster** at 16k tokens than masking alone (`fused_noskip`), close to the ideal 2×.
- **Autotuning** picked `BLOCK_M=128, BLOCK_N=64, 8 warps, 3 stages` for most shapes, and `BLOCK_N=32, 4 warps, 2 stages` for long unmasked sequences.

Caveats: one GPU, one batch/head shape, one run each; PyTorch chose its own SDPA backend and the benchmark did not record which one.

![bf16 causal latency](results/bench_bf16_causal_20261220-150506_latency.png)
![bf16 memory](results/bench_bf16_full_20261220-150449_memory.png)

### Profiling

PyTorch profiler, bf16, 4,096 tokens, no mask, 10 calls each ([`results/profile_torch_*.txt`](results/)). Nsight Compute could not run: the cluster blocks GPU performance counters for regular users (`ERR_NVGPUCTRPERM`).

| | Naive | Fused |
|---|---:|---:|
| Kernel launches per call | 9 | 1 |
| GPU time per call | 27.9 ms | 1.53 ms |
| Time in matmuls (Q·Kᵀ, P·V) | 56% (fp32, CUDA cores) | all inside the one kernel |
| Time in softmax | 21% | — |
| Time in elementwise passes (scaling, dtype casts) | 23% | — |

- **The memory traffic alone costs 8× the whole fused kernel.** Softmax and the elementwise passes do almost no arithmetic; they stream the N×N score matrix (4 × 16 × 4096² values, 4.3 GB in fp32) to and from GPU memory. Together they take 12.3 ms per call, against 1.53 ms for the entire fused kernel.
- **Caveat on the naive speedup.** The naive baseline upcasts to fp32 for a stable reference, so its matmuls run as fp32 SIMT GEMMs (`cutlass_80_simt_sgemm`) on CUDA cores, not tensor cores. Part of the 17× speedup therefore comes from using tensor cores, not only from fusion. The comparison with PyTorch SDPA, which uses tensor cores and fused attention, is the like-for-like one.

## References

- Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* (2022)
- Dao, *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning* (2023)
- Milakov & Gimelshein, *Online normalizer calculation for softmax* (2018)
- Triton tutorials: fused softmax, matrix multiplication, fused attention

## License

MIT
