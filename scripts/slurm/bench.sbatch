#!/bin/bash
# Run the correctness tests and benchmarks on one GPU.
# Adjust partition / gres / module names to your cluster.
#SBATCH --job-name=fattn-bench
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=results/slurm-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

# module load cuda/12.8        # if your cluster uses modules
source .venv/bin/activate      # or: conda activate fattn

# The cluster runs jobs through CUDA MPS, capped at 25% of the GPU by default.
# Ask for the whole GPU so results are comparable (no effect without MPS).
export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=100

nvidia-smi
python scripts/env_check.py
pytest -q

for dtype in fp16 bf16; do
  python bench/bench_attention.py --dtype "$dtype"
  python bench/bench_attention.py --dtype "$dtype" --causal
done

# FP8 vs bf16 (FP8 tensor cores need sm_89+)
python bench/bench_attention.py --dtype bf16 --fp8 --only fused sdpa fused_fp8 fused_fp8_pv
python bench/bench_attention.py --dtype bf16 --causal --fp8 --only fused sdpa fused_fp8 fused_fp8_pv

python bench/max_seq_len.py --dtype bf16
python bench/plot.py results/bench_*.csv
