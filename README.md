# Learning PDE Time-Stepping with Neural Cellular Automata

Code for *Learning PDE Time-Stepping with Neural Cellular Automata* by Esha Saha and Hao Wang
(manuscript ARRAY-D-26-05598, journal *Array*).

The release `v1.1-R2` is the code for the second revision of the manuscript. It contains:

- `nca_pde/` and `scripts/`: the pipeline used for the revision. Every model and table uses the same
  test initial conditions, finite-difference solver and evaluation code.
- `original_submission/`: the original-submission code. Some results from it are kept in the
  manuscript (see the table below).

## Installation

```bash
git clone https://github.com/esha-saha/PDE-Time-stepping-using-NCA.git
cd PDE-Time-stepping-using-NCA
pip install -r requirements.txt          # torch, numpy, matplotlib
bash scripts/smoke_test.sh               # a few minutes; must end with "SMOKE TEST PASSED"
```

Run all commands from the repository root. A GPU is recommended; everything also runs on CPU (slowly).

## Repository layout

```
nca_pde/                 PDE solvers, test initial conditions, models, training, evaluation
  pdes.py                heat, Burgers, Fisher-KPP, Allen-Cahn, advection, 2D Burgers, 2D advection
  models.py              NCA (+ variants in NCA_VARIANTS), PDE-Net, FNO, IC-PR-CNN, PINN, local CNN
  train.py, evaluate.py
scripts/
  prepare_data.py        shared test set (200 ICs) and exact / converged reference solutions
  run_one.py             train + evaluate one (PDE, model, noise level, seed); resumable
  make_jobs.py           list of all runs of the main study      -> jobs/all.txt
  make_round2.py         runs added in the second revision        -> jobs/round2.txt
  node_worker.py         runs a job list on the visible GPUs (several runs per GPU)
  aggregate.py           collects results/ into the tables        -> tables/
  figures.py, growth_fit.py, timing.py, sanity_checks.py, table4_original.py
  gate_sparsity.py, summarize_round2.py
  advection_laxwendroff.py, eval_advection_lw.py, old_advection_noise.py   (advection study)
  smoke_test.sh
slurm/                   job scripts used on a Slurm cluster (set --account before use)
original_submission/     neural_cafe.py, baselines_pinn_pdenet_fno.py, pde_shared.py, model_scaling.py
```

## Main pipeline

```bash
python scripts/prepare_data.py --pde all --data data           # test ICs + references
python scripts/make_jobs.py --seeds 3 > jobs/all.txt
python scripts/node_worker.py --jobs jobs/all.txt --slots_per_gpu 4
python scripts/aggregate.py --results results --out tables
```

A single run, for example the NCA on Burgers with training seed 0:

```bash
python scripts/run_one.py --pde burgers --model nca --sigma 0 --seed 0
```

Results go to `results/<pde>/<model>/sig<sigma>/seed<seed>/`: `metrics.json` holds the summary numbers and
the configuration, `errors.npz` holds the per-step, per-IC errors and `ckpt.pt` is the trained model.
Options: `--model` (`nca`, `nca_nogate`, ..., `pdenet`, `fno`, `icprcnn`, `pinn_mlp`, `rescnn`), `--pde`,
`--sigma` (training-noise level), `--seed`, `--lr` (overrides the default learning rate) and `--l1`
(overrides the l1 penalty on the NCA gates).

### Second-revision runs

These are the no-gate ablation, extra seeds, the learning-rate checks and the gated NCA without the l1 penalty.

```bash
python scripts/make_round2.py
python scripts/node_worker.py --jobs jobs/round2.txt --slots_per_gpu 4
python scripts/summarize_round2.py
python scripts/gate_sparsity.py --model nca
python scripts/gate_sparsity.py --model nca_nogate      --out tables/gate_sparsity_nogate.txt
python scripts/gate_sparsity.py --model nca_l1-0        --out tables/gate_sparsity_l1-0.txt
```

### Slurm

`slurm/setup_env.sh` builds the environment once. `slurm/array.sbatch` runs a job list on one GPU node
per array task; finished runs are skipped and interrupted runs resume from their checkpoint.

```bash
sbatch slurm/prepare.sbatch
sbatch --array=0-3 slurm/array.sbatch                             # jobs/all.txt
JOBS=jobs/round2.txt sbatch --export=ALL slurm/array.sbatch       # another job list
sbatch slurm/lw.sbatch                                            # Lax-Wendroff advection, 3 seeds
```

## Which script produces which table or figure

| Manuscript | Script(s) |
|---|---|
| Table 4 (main comparison), Table C.10 (2D problems) | `run_one.py` → `aggregate.py` (`tables/T4_main.*`) |
| Table 5 (comparison with exact / converged references) | `prepare_data.py` (references), `aggregate.py` |
| Table 7 (stencil shares), Table C.15 (stencil removal, latent initialization) | `run_one.py` (gate analysis), `aggregate.py` (`T6_gates`, `T7_ablation`, `latent_zero`) |
| Table C.16 (NCA with and without gates; sparsity) | `make_round2.py` runs (`nca_nogate`, `--lr 0.001`, `--l1 0`), `summarize_round2.py`, `gate_sparsity.py` |
| Table 9 (computational cost) | `timing.py`, `aggregate.py` |
| Table C.12 (error distribution), Table C.14 (absolute errors) | `aggregate.py` |
| Table C.13, Figure C.5 (error growth) | `growth_fit.py` |
| Figures 2 and 3 | `figures.py` |
| Table C.11, shared protocol (upwind, CFL 0.5) | `run_one.py --pde advection --model nca` |
| Table C.11, Lax–Wendroff (three seeds) | `advection_laxwendroff.py --seed {42,1,2}`, then `eval_advection_lw.py` (shared 200-IC test set) |
| Table C.11, centred scheme | `old_advection_noise.py --scheme centered --cfl 0.01` with `--N 128 --L 1` (original grid) or `--N 64 --L 1` (standard grid) |
| Table 6 (noise), Lax–Wendroff advection NCA | `advection_laxwendroff.py --sigma {0,0.05,0.1}` |
| Table 6 (noise), other entries; Table 8 (parameter-matched comparison); Figure 4 (kernel and channel ablation); FNO† entries of Table 4 | `original_submission/` |

## Learning rates

| Model | Learning rate |
|---|---|
| NCA (all variants), PDE-Net, local CNN, FNO | 1e-4 |
| IC-PR-CNN, PINN | 1e-3 |
| Lax–Wendroff and centred advection NCA | 1e-3 |
| Learning-rate checks | FNO at 5e-4 and 1e-3; NCA at 1e-3 on advection and Burgers (`--lr`) |

In the original-submission code, NCA uses 1e-3. `baselines_pinn_pdenet_fno.py` uses its default `--lr 1e-4`,
FNO uses `min(lr, fno_lr) = 1e-4` and the IC-PR-CNN uses `max(lr, pinn_lr) = 1e-3`. The values `fno_lr` and
`pinn_lr` are set in `model_scaling.py`.

## Original-submission code

The files in `original_submission/` are kept as they were run, so that the retained results can be
traced to them. Run them from inside that folder, since they import each other. `neural_cafe.py` saves figures to
absolute paths on the authors' cluster; change those `plt.savefig` paths before running it elsewhere.

## Not in the repository

Trained checkpoints, raw error arrays (`results/`) and cached data (`data/`) are not committed because of
their size; the commands above regenerate them.
