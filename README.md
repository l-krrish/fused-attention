# Fused Attention Kernel

A FlashAttention-style fused attention forward kernel, written in Triton (with a CUDA C++ port planned), benchmarked against a naive PyTorch baseline and PyTorch's `scaled_dot_product_attention` (SDPA).

> **Status:** complete. The Triton kernel, its FP8 path and a hand-written CUDA C++ version pass all 298 correctness tests on an RTX PRO 6000 Blackwell and are benchmarked below. Every number here comes from a real run.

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
- [x] Benchmarks: naive (fp32 and bf16) vs. this kernel vs. CUDA C++ vs. FP8 vs. PyTorch SDPA
- [x] Profiling notes (Nsight Compute and PyTorch profiler)
- [x] Naive baseline in fp16/bf16 (tensor-core matmuls), to isolate what fusion alone saves
- [x] CUDA C++ version of the kernel (warp-shuffle reductions, no register spills on sm_120)
- [x] FP8 (e4m3) path: per-tensor scales, Q·Kᵀ in FP8, P·V in fp16 or FP8
- [x] GPU results for the three items above (298 tests pass)

## Results

NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120, 188 SMs, 95 GiB), PyTorch 2.11 (CUDA 12.8), Triton 3.6, nvcc 13.5. Batch 4, 16 heads, head dim 128. Median latency from `triton.testing.do_bench`, one run per configuration; an earlier full run matched these timings within about 1%. Raw data in [`results/`](results/).

Implementations compared:

| Name | What it is |
|---|---|
| **Fused** | this Triton kernel |
| **SDPA** | `torch.nn.functional.scaled_dot_product_attention` (PyTorch's fused attention) |
| **Naive (bf16)** | unfused PyTorch: full N×N matrix in memory, bf16 matmuls on tensor cores |
| **Naive (fp32)** | same, computed in fp32 (matmuls on CUDA cores); the accuracy reference |
| **Fused, CUDA C++** | the same algorithm hand-written in CUDA C++, on CUDA cores (no tensor cores) |
| **Fused FP8** | the Triton kernel with FP8 e4m3 inputs (Q·Kᵀ in FP8, or both matmuls in FP8) |

### bf16, no mask

| Seq len | Fused | SDPA | Naive (bf16) | Naive (fp32) | CUDA C++ | Fused TFLOP/s | Fused vs SDPA | Fused vs naive (bf16) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 0.057 ms | 0.070 | 0.150 | 0.408 | 0.81 | 150 | 1.22× faster | 2.6× |
| 2,048 | 0.450 | 0.482 | 2.80 | 7.03 | 11.3 | 306 | 1.07× faster | 6.2× |
| 8,192 | 6.29 | 6.36 | 44.3 | 107.4 | 177.6 | 350 | 1.01× faster | 7.0× |
| 16,384 | 24.9 | 25.3 | 168.0 | out of memory | 705.7 | 353 | 1.02× faster | 6.7× |

### bf16, causal

| Seq len | Fused | SDPA | Naive (bf16) | Fused, no tile skipping | Fused TFLOP/s | Fused vs SDPA | Fused vs naive (bf16) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 0.050 ms | 0.058 | 0.197 | 0.058 | 87 | 1.17× faster | 4.0× |
| 2,048 | 0.286 | 0.294 | 4.41 | 0.460 | 241 | 1.03× faster | 15× |
| 8,192 | 3.43 | 3.41 | 71.6 | 6.36 | 320 | 0.99× (tie) | 21× |
| 16,384 | 13.3 | 13.1 | 273.4 | 25.4 | 331 | 0.99× (tie) | 21× |

### FP8 vs bf16 (Triton kernel)

| Seq len | bf16 | FP8 Q·Kᵀ | FP8 both matmuls | FP8 both: TFLOP/s | vs bf16 | vs SDPA |
|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 0.450 ms | 0.405 | 0.344 | 400 | 1.31× | 1.39× |
| 8,192 | 6.27 | 5.44 | 4.62 | **476** | 1.36× | 1.38× |
| 16,384 | 24.9 | 22.0 | 18.5 | 475 | 1.35× | 1.37× |

No mask; causal gives 1.13× (Q·Kᵀ only) and 1.30× (both) at 16k tokens. Inputs are quantized once outside the timed region, as with an FP8 KV cache. Accuracy (relative L2 error vs. exact attention, CPU tests on random inputs): about 4–5% with FP8 Q·Kᵀ only, about 7–8% with both matmuls in FP8; the kernel itself adds about 0.03% on top of FP8 rounding.

### Memory

| | Extra memory at 8k tokens | Longest sequence that fits (bf16, 95 GiB) |
|---|---:|---:|
| Naive (fp32) | 33.1 GiB | 8,192 |
| Naive (bf16) | 16.1 GiB | 16,384 |
| Fused, SDPA | 128 MiB (just the output) | ≥ 262,144 (sweep limit) |

### What the numbers show

- **Matches PyTorch's fused attention.** From 4k tokens up, within ±2% of SDPA in every configuration; up to 1.22× faster at short sequences. 353 TFLOP/s peak in bf16.
- **What fusion alone buys.** Against unfused attention with the same bf16 tensor-core matmuls: 7× faster unmasked and 21× faster causal at 8k tokens (unfused attention computes the whole matrix and then masks it), 129× less memory, and 16× longer sequences before running out of memory.
- **Tensor cores matter even more than fusion.** The CUDA C++ kernel does the same fusion on CUDA cores and reaches about 12 TFLOP/s: 28× slower than the Triton kernel, and about 4× slower than *unfused* attention on tensor cores (unmasked; 1.3× slower causal). Both are needed.
- **FP8 adds 1.35×** on top of bf16 (476 TFLOP/s, 1.38× SDPA) when both matmuls run in FP8, at a real accuracy cost; FP8 for Q·Kᵀ alone gives 1.13×. The gain is far from 2× because the softmax exponentials and rescaling do not get faster, and one matmul stays in fp16 in the default mode.
- **Causal tile skipping** makes causal attention 1.9× faster than masking alone at 16k tokens (ideal 2×).
- **Autotuning** chose `BLOCK_M=128, BLOCK_N=64, 8 warps, 3 stages` for most bf16 shapes and `BLOCK_N=32, 4 warps, 2 stages` for long unmasked ones; FP8 preferred 4 warps.

Caveats: one GPU, one batch/head shape, one run per point; PyTorch picked its own SDPA backend and the benchmark did not record which; FP8 accuracy was measured on random inputs, and real activations with outliers would need finer-grained scales.

![bf16 latency, all implementations](results/bench_bf16_full_20261220-164740_latency.png)
![FP8 vs bf16 latency](results/bench_bf16_full_fp8_20261220-164855_latency.png)
![bf16 memory](results/bench_bf16_full_20261220-164740_memory.png)

### Profiling

bf16, 4,096 tokens, no mask. Raw data in [`results/`](results/): `ncu_*.csv` (Nsight Compute) and `profile_torch_*.txt` (PyTorch profiler).

**Nsight Compute** (hardware counters, one call each; "compute" = SM throughput, "memory" = memory-system throughput, both as % of peak):

| Kernel | Time | Share | Compute | Memory |
|---|---:|---:|---:|---:|
| **Naive**: Q·Kᵀ, fp32 GEMM on CUDA cores | 9.74 ms | 35% | 50% | 90% |
| **Naive**: scaling passes over the N×N matrix (2 kernels) | 5.76 ms | 20% | 2% | 92% |
| **Naive**: softmax | 5.81 ms | 21% | 26% | 92% |
| **Naive**: P·V, fp32 GEMM on CUDA cores | 6.35 ms | 23% | 64% | 82% |
| **Naive**: dtype casts (4 kernels) | 0.46 ms | 2% | 3–28% | 80–93% |
| **Naive total** (9 kernels) | **28.1 ms** | | **38%** | **89%** |
| **Fused** (1 kernel) | **1.65 ms** | | **77%** | **46%** |

(Time-weighted averages for the totals. Nsight Compute locks clocks, so its times are slightly longer than the benchmark's.)

- **Naive attention is memory-bound; the fused kernel is compute-bound.** The scaling and softmax passes keep the memory system above 90% busy while the SMs sit at 2–26%: they only stream the 4.3 GB N×N matrix. Together they take 11.6 ms, 7× the entire fused kernel.
- **The fused kernel moves the bottleneck to the tensor cores**: 77% of peak SM throughput with memory at 46%, which is where a well-fused attention kernel should be.
- The naive GEMMs are fp32 SIMT GEMMs on CUDA cores (`cutlass_80_simt_sgemm`), because the fp32 reference upcasts; see the bf16 naive baseline above for the fusion-only comparison.
- The GPU does not expose DRAM byte counters under the usual metric names (`dram__bytes_read.sum`), so this uses throughput percentages instead of bytes moved.

**PyTorch profiler** (10 calls each) agrees: naive is 9 kernel launches and 27.9 ms per call; fused is 1 launch and 1.53 ms.

## References

- Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* (2022)
- Dao, *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning* (2023)
- Milakov & Gimelshein, *Online normalizer calculation for softmax* (2018)
- Triton tutorials: fused softmax, matrix multiplication, fused attention

## License

MIT
