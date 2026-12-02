#!/bin/bash
# Test ICs + exact / fine-grid references for all PDEs (one GPU is plenty, ~20-40 min).
#SBATCH --job-name=nca-prep
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1               # CHECK: Trillium may also accept --gpus-per-node=1
#SBATCH --time=02:00:00
#SBATCH --account=CHANGE_ME                # e.g. def-yourpi or rrg-yourpi
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
python scripts/prepare_data.py --pde all --data data
python scripts/timing.py --pde heat    --out results/timing_heat.json
python scripts/timing.py --pde burgers --out results/timing_burgers.json
