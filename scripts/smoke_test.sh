#!/bin/bash
# Exercise every code path with tiny settings (~2-5 min on the GPU login node, longer on CPU).
#   bash scripts/smoke_test.sh            # uses cuda if available
# Must end with "SMOKE TEST PASSED". If not, send the last 40 lines of smoke/smoke.log.
set -uo pipefail
cd "$(dirname "$0")/.."
rm -rf smoke && mkdir -p smoke
LOG=smoke/smoke.log
fail=0
run() { echo "+ $*" >> $LOG; "$@" >> $LOG 2>&1 || { echo "FAILED: $*"; fail=1; }; }
run python scripts/prepare_data.py --pde heat,burgers,allen_cahn,advection2d --n_test 4 --n_max 200 --factor 2 --data smoke/data
for pde in heat burgers fisher allen_cahn advection burgers2d advection2d; do
  for m in nca pdenet fno rescnn picnn icprcnn pinn_mlp persistence; do
    run python scripts/run_one.py --pde $pde --model $m --smoke --n_max 100 --out smoke/results --data smoke/data
  done
done
for m in nca_nogate nca_learnstencil nca_c1 nca_featnorm nca_no_lap nca_c64 pdenet_moment; do
  run python scripts/run_one.py --pde heat --model $m --smoke --n_max 100 --out smoke/results --data smoke/data
done
run python scripts/run_one.py --pde heat --model nca --sigma 0.05 --smoke --n_max 100 --out smoke/results --data smoke/data
run python scripts/run_one.py --pde heat --model pinn_mlp --sigma 0.1 --smoke --n_max 100 --out smoke/results --data smoke/data
run python scripts/run_one.py --pde heat --model fno --sigma 0.1 --smoke --n_max 100 --out smoke/results --data smoke/data
# resume path: a run interrupted by the time limit must continue from its checkpoint
python scripts/run_one.py --pde heat --model nca --seed 9 --n_opt 6 --R 6 --B 2 --n_test 4 --n_max 100 \
    --ckpt_every 2 --time_limit_h 0.000001 --out smoke/results --data smoke/data >> $LOG 2>&1
[ $? -eq 3 ] || { echo "FAILED: time-limit exit code (expected 3)"; fail=1; }
python scripts/run_one.py --pde heat --model nca --seed 9 --n_opt 6 --R 6 --B 2 --n_test 4 --n_max 100 \
    --ckpt_every 2 --out smoke/results --data smoke/data >> $LOG 2>&1 || { echo "FAILED: resume"; fail=1; }
run python scripts/run_one.py --pde heat --model nca --N 32 --smoke --out smoke/results --data smoke/data
run python scripts/run_one.py --pde heat --model fno --lr 1e-3 --smoke --out smoke/results --data smoke/data
run python scripts/timing.py --pde heat --n_steps 20 --batches 1,8 --reps 2 --out smoke/results/timing_heat.json
run python scripts/sanity_checks.py
# smoke runs are flagged smoke=True and skipped by aggregate; check it at least runs
run python scripts/aggregate.py --results smoke/results --out smoke/tables
run python scripts/figures.py --results smoke/results --data smoke/data --out smoke/figures --snapshot burgers
n=$(ls smoke/results/*/*/sig*/seed*/metrics.json 2>/dev/null | wc -l)
echo "metrics files written: $n (expected 69)"
grep -h "\[done\]" smoke/results/heat/nca/sig0/seed0/log.txt | tail -1
if [ $fail -eq 0 ] && [ "$n" -ge 69 ]; then echo "SMOKE TEST PASSED"; else echo "SMOKE TEST FAILED - see $LOG"; fi
