#!/bin/bash
# Lax-Wendroff advection NCA (Table C.11), three training seeds on one GPU.
#SBATCH --job-name=nca-runs
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --time=03:00:00                 # CHECK: max walltime on the Trillium GPU partition
#SBATCH --account=CHANGE_ME                # your allocation, e.g. def-yourpi
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
for s in 42 1 2; do          # 42 = the original run; 1, 2 = extra seeds
  python scripts/advection_laxwendroff.py --sigma 0 --seed $s --out results_adv_lw > logs/lw_seed$s.out 2>&1 &
done
wait
