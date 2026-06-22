# AAC Configuration Generalization — Overtuning Study

**Seminar project: Topic 5 — Configuration Generalization**
*Department of Computer Science, University Seminar on Automated Algorithm Configuration*

**Authors:** Anmol Mathur, Rohit Mamgain

---

## Research question

> Does better resampling reduce configuration overfitting in Bayesian-Optimization-based Automated Algorithm Configuration (AAC)?

| Component | This experiment |
|---|---|
| Target problem | Traveling Salesperson Problem (TSP) |
| Target algorithm | Simulated Annealing (SA) |
| Configurator | Bayesian Optimization — Optuna TPE (+ Random Search baseline) |
| Comparison axis | Resampling strategy used to estimate configuration quality |
| Conceptual anchor | Schneider, Bischl & Feurer, *Overtuning in HPO*, AutoML 2025 |

---

## Background

Algorithm configurators are trained on a fixed set of instances. Configurations that perform well on training instances do not always generalise — this is the AAC analogue of overfitting in machine learning.

The key quantity is the **generalisation gap**:

```
gap = test_cost(θ*) − validation_cost(θ*)
```

where `θ*` is the configuration selected by the configurator. A positive gap means the selected configuration is worse on unseen instances than the training signal suggested.

**What "resampling" means in AAC (important distinction)**

In AAC there is no model trained on folds — a configuration `θ` is only *evaluated* on instances. A resampling strategy defines the **estimator of configuration quality** `Ĉ(θ)` that the configurator minimises. Higher-variance estimators (e.g. holdout over a tiny subset) cause the configurator to chase noise, leading to overtuning.

```
Ĉ(θ) = (1/|Π_train|) Σ_{π ∈ Π_train} m(θ, π)
```

The four estimators compared, in order of decreasing variance:

| Code key | Report name | Description |
|---|---|---|
| `holdout` | holdout | Fixed 20 % validation subset |
| `cv5` | 5-fold instance resampling | 5-fold split over training instances |
| `repeated_cv5` | repeated 5-fold instance resampling | 3 × 5-fold with different splits |
| `bootstrap_oob` | bootstrap OOB | 10 bootstrap resamples; OOB instances are validation |

The optimizer sees **only** `validation_cost`. `test_cost` is logged for analysis and never fed back to the optimizer.

---

## Dataset

Synthetic TSP instances, generated with fixed seeds — full control over size, diversity, and composition. Three families mirror the standard DIMACS TSP Challenge generators:

| Family | Generator analogue | Description |
|---|---|---|
| `uniform` | portgen / RUE | Cities uniform in the unit square |
| `clustered` | portcgen | 3–5 Gaussian clusters, centres uniform in the square |
| `mixed` | — | Blend of uniform and clustered points |

**Scale:** 50 cities, 150 training instances + 100 test instances per family.
Stored under `/local/anmol/datasets/tsp/` (not committed to this repo due to size; regenerate with the script below).

Performance metric — normalised tour gap:
```
m(θ, π) = (tour_length(θ, π) − best_known(π)) / best_known(π)
```
`best_known` is approximated by multi-start nearest-neighbour + 2-opt (20 starts); consistent across all configurations.

---

## SA configuration space

| Parameter | Type | Range |
|---|---|---|
| `initial_temperature` | float (log) | 1 – 1000 |
| `cooling_rate` | float | 0.80 – 0.999 |
| `iterations_per_temp` | int | 10 – 300 |
| `move_type` | categorical | swap, insert, 2-opt |
| `restarts` | int | 0 – 10 |

Two config-space variants are run:

- **`full`** — `move_type` is part of the search space (realistic AAC; overtuning shows in the generalisation gap).
- **`fixed_2opt`** — `move_type` fixed to 2-opt; tunes only continuous/integer params (removes the structural 2-opt performance cliff and makes the ECDF of relative overtuning cleanly discriminating, matching the paper's headline figure).

---

## Setup

Requires Python ≥ 3.10. No GPU needed.

```bash
git clone <this-repo>
cd aac_tsp_overtuning

python3 -m venv .venv
source .venv/bin/activate
python -m ensurepip --upgrade && pip install -U pip
pip install -r requirements.txt
pip install -e .
```

### Regenerate instances and best-known references

```bash
# Creates /local/anmol/datasets/tsp/ (or change --data_dir)
python scripts/generate_instances.py --n_cities 50 --n_train_pool 150 --n_test 100
python scripts/compute_best_known.py --n_cities 50 --n_starts 20
```

---

## Running experiments

### Option A — smoke test (< 1 min, confirms the pipeline works)

```bash
python scripts/create_experiments.py --profile smoke
bash scripts/run_experiments.sh
python scripts/postprocess.py
python scripts/make_plots.py
```

### Option B — pilot (54 runs, ~30 s on 32 cores, first real signal)

```bash
python scripts/create_experiments.py --profile pilot
# GNU parallel (if available):
cat scripts/run_experiments.sh | parallel -j 32
# or xargs:
tail -n +3 scripts/run_experiments.sh | xargs -P 32 -I{} bash -c '{}'
# or serial:
bash scripts/run_experiments.sh

python scripts/postprocess.py
python scripts/make_plots.py
```

### Option C — full final experiment (720 runs, ~8 min on 48 cores)

The `run_final.sh` driver generates runs, executes them in parallel, and post-processes + plots both config-space variants automatically.

```bash
# Optionally in a detached screen session:
screen -dmS aac bash scripts/run_final.sh
# Monitor:
tail -f results/final_run.log
# Done when this file appears:
ls results/FINAL_COMPLETE
```

Results land in `results/raw/full/`, `results/raw/fixed_2opt/`, and the corresponding `figures/` subdirectories.

### Running a single cell

```bash
python scripts/main.py \
    --optimizer optuna_tpe \
    --resampling cv5 \
    --config_space fixed_2opt \
    --train_family mixed \
    --train_size 25 \
    --bo_budget 50 \
    --seed 0
```

---

## Experiment profiles

| Profile | YAML | Runs | Purpose |
|---|---|---|---|
| smoke | `configs/smoke.yaml` | 2 | Pipeline check (minutes) |
| pilot | `configs/pilot.yaml` | 54 | First real signal (full space) |
| pilot_fixed2opt | `configs/pilot_fixed2opt.yaml` | 54 | Verify ECDF separation (fixed_2opt) |
| final | `configs/final.yaml` | 720 | Full result (both config spaces) |

Cost knobs in any YAML: `solver_repeats`, `cv_repeats`, `bootstrap_repeats`, `test_size`, `bo_budget`, `max_steps`.

---

## Output structure

```
results/
  raw/
    full/          one CSV + JSON sidecar per run (full config space)
    fixed_2opt/    one CSV + JSON sidecar per run (fixed_2opt config space)
  processed/
    full/incumbent_trajectories.csv
    fixed_2opt/incumbent_trajectories.csv
  summaries/
    full/{final_summary,condition_summary}.csv
    fixed_2opt/{final_summary,condition_summary}.csv
  final_run.log
  FINAL_COMPLETE   (sentinel; appears when run_final.sh finishes)

figures/
  full/            7 figures from the full config space
  fixed_2opt/      7 figures from the fixed_2opt config space
```

**Per-run CSV columns:** `trial_id`, `optimizer`, `config_space`, `resampling`, `train_family`, `train_size`, `seed`, SA parameters, `validation_cost`, `test_cost`, `test_cost_{uniform,clustered,mixed}`, `is_incumbent`, runtimes.

**Trajectory CSV columns:** `val_t` (non-increasing incumbent validation cost), `test_t`, `generalization_gap_t`, `overtuning_t`, `relative_overtuning_t`.

---

## Results summary

Results from the full final experiment (720 runs: 2 config spaces × 2 optimizers × 4 resamplings × 3 families × 3 train sizes × 5 seeds).

### Full config space — generalisation gap by resampling

| Resampling | Mean gap | Proportion of runs with overtuning | Mean runtime / run (s) |
|---|---|---|---|
| holdout | **0.0066** | **16.2 %** | 2.2 |
| cv5 (5-fold instance resampling) | 0.0018 | 12.3 % | 10.3 |
| repeated_cv5 | 0.0006 | 7.7 % | 30.7 |
| bootstrap OOB | 0.0006 | 5.8 % | 37.5 |

Holdout has the largest generalisation gap and the most overtuning events. Stronger estimators (repeated CV, bootstrap OOB) nearly eliminate the gap, at a runtime cost of ~14–17×.

### Fixed_2opt config space — relative overtuning by resampling (ECDF headline)

| Resampling | Mean relative overtuning | Proportion with overtuning |
|---|---|---|
| holdout | **0.137** | **25.2 %** |
| cv5 | 0.039 | 17.8 % |
| bootstrap OOB | 0.055 | 17.2 % |
| repeated_cv5 | **0.035** | **16.2 %** |

Fixing the move type reveals the relative-overtuning signal: holdout overshoots the optimal configuration by 13.7 % on average; repeated 5-fold instance resampling reduces this to 3.5 %.

### Composition / distribution shift

Training on `mixed` instances is the most robust configuration choice: it achieves the lowest mean test gap when evaluated on any test family. The dominant axis is test-family difficulty (clustered instances are easier to generalise to than uniform ones), not the symmetric "match" between train and test family.

---

## Source layout

```
src/aac_tsp/
  instances.py     TSP instance generation and IO (three families)
  solver_sa.py     Simulated Annealing; inner loop numba-JIT compiled
  resampling.py    Four resampling strategies (holdout, cv5, repeated_cv5, bootstrap_oob)
  objective.py     Maps a configuration to a validation cost via a resampling plan
  optimizers.py    Optuna TPE and Random Search wrappers; suggest_config()
  runner.py        Full BO loop for one experiment cell; RunConfig dataclass
  best_known.py    Multi-start NN + 2-opt reference lengths for normalisation
  metrics.py       Overtuning, relative overtuning, generalisation gap (Schneider et al.)
  postprocess.py   Aggregate raw CSVs → trajectories + summaries
  plotting.py      7 report figures

scripts/
  generate_instances.py   Create instance .npz files
  compute_best_known.py   Compute and save best_known.csv
  create_experiments.py   Expand a profile YAML → run_experiments.sh
  main.py                 Single-cell entry point (CLI → RunConfig → run_experiment)
  postprocess.py          CLI wrapper for postprocess.build_outputs
  make_plots.py           CLI wrapper for plotting.make_all
  run_final.sh            Full final driver: generate → run → postprocess → plot
  collect_results.py      (helper) Spot-check raw CSV completeness

configs/
  smoke.yaml          2 runs — pipeline check
  pilot.yaml          54 runs — first real signal
  pilot_fixed2opt.yaml 54 runs — verify ECDF separation
  final.yaml          720 runs — complete experiment
```

---

## Reference

Lennart Schneider, Bernd Bischl, and Matthias Feurer. **Overtuning in Hyperparameter Optimization.** In *Proceedings of the 4th International Conference on Automated Machine Learning (AutoML 2025)*, PMLR Vol. 293, pp. 17/1–43.
https://proceedings.mlr.press/v293/schneider25a.html
