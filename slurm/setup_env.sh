#!/bin/bash
# One-time setup on the Trillium GPU login node (ssh trillium-gpu.scinet.utoronto.ca).
# Compute nodes have no internet, so the environment is built here, on the login node.
# CHECK: module names below follow the Alliance software stack; run `module avail python`
#        on trig-login01 and adjust if the versions differ.
set -euo pipefail
module load StdEnv/2023 python/3.11          # CHECK
cd "$(dirname "$0")/.."
virtualenv --no-download "$SCRATCH/nca_env"
source "$SCRATCH/nca_env/bin/activate"
pip install --no-index --upgrade pip
pip install --no-index torch numpy matplotlib   # Alliance wheelhouse; drop --no-index if unavailable
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
