# sourced by the job scripts
module load StdEnv/2023 python/3.11          # CHECK: same modules as setup_env.sh
source "$SCRATCH/nca_env/bin/activate"
export PYTHONUNBUFFERED=1
