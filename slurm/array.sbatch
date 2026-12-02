#!/bin/bash
# Each array task is one whole 4-GPU node running a worker that packs SLOTS runs per GPU and
# pulls jobs from JOBS until the list is done. Launch as many array tasks (nodes) as you like:
#   sbatch --array=0-3 slurm/array.sbatch          # 4 nodes, jobs/all.txt
#   JOBS=jobs/round2.txt sbatch --export=ALL slurm/array.sbatch   # another job list
# Re-submitting the same script later resumes checkpointed runs and skips finished ones.
#SBATCH --job-name=nca-runs
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --time=03:00:00                 # CHECK: max walltime on the Trillium GPU partition
#SBATCH --account=CHANGE_ME                # your allocation, e.g. def-yourpi
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
JOBS=${JOBS:-jobs/all.txt}
SLOTS=${SLOTS:-4}
WALL_H=3
python scripts/node_worker.py --jobs "$JOBS" --walltime_h "$WALL_H" --slots_per_gpu "$SLOTS" \
       --threads 4 --out results --data data
