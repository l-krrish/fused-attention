#!/bin/bash
# Profile naive vs. fused attention: PyTorch profiler always, Nsight Compute if available.
# Adjust partition / gres / module names to your cluster.
#SBATCH --job-name=fattn-profile
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=results/slurm-profile-%j.out

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate

# The cluster runs jobs through CUDA MPS, capped at 25% of the GPU by default.
# Ask for the whole GPU so results are comparable (no effect without MPS).
export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=100

N=4096
python scripts/profile_torch.py --seq-len "$N"

# Nsight Compute: prefer the CUDA toolkit's copy (newest), then PATH, then other installs.
NCU=$(ls /usr/local/cuda/bin/ncu 2>/dev/null || command -v ncu || ls /usr/local/cuda*/bin/ncu /opt/nvidia/nsight-compute/*/ncu 2>/dev/null | head -1)
if [ -z "$NCU" ]; then
  echo "ncu not found; skipping Nsight Compute (try: module load cuda)."
  exit 0
fi
echo "using $NCU"

METRICS=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed

for impl in naive fused; do
  "$NCU" --profile-from-start off --metrics "$METRICS" --csv --page raw --print-units base \
    python scripts/ncu_target.py --impl "$impl" --seq-len "$N" \
    > "results/ncu_${impl}_N${N}.csv"
  if grep -q ERR_NVGPUCTRPERM "results/ncu_${impl}_N${N}.csv"; then
    echo "ncu: GPU performance counters are blocked for this user (ERR_NVGPUCTRPERM)."
    echo "An admin has to allow profiling (NVreg_RestrictProfilingToAdminUsers=0)."
    echo "The PyTorch profiler results above are still valid."
    rm -f results/ncu_*_N${N}.csv
    exit 0
  fi
done

python scripts/summarize_ncu.py "results/ncu_naive_N${N}.csv" "results/ncu_fused_N${N}.csv"
