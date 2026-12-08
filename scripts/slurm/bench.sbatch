#!/bin/bash
# Run the correctness tests and benchmarks on one GPU.
# Adjust partition / gres / module names to your cluster.
#SBATCH --job-name=fattn-bench
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=results/slurm-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

# module load cuda/12.8        # if your cluster uses modules
# source .venv/bin/activate    # or conda activate fattn

nvidia-smi
python scripts/env_check.py
pytest -q

for dtype in fp16 bf16; do
  python bench/bench_attention.py --dtype "$dtype"
  python bench/bench_attention.py --dtype "$dtype" --causal
done
