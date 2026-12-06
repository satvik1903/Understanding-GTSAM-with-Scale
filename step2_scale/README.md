# Step 2 — Scaling study, Approach 1: code

Approach 1 grows synthetic sphere, torus and cube pose graphs from about 500 to 64,000 poses at a
constant local structure, and measures GTSAM's chordal initialization and solvers at every size.

**The results, with a README per step and the presentation, are in [`results/`](../results/README.md).**
This file maps each step to its code and output folder. Output paths are defined in
[`paths.py`](paths.py).

| step | what | scripts | output |
|---|---|---|---|
| 1 | growing datasets (constant spacing, constraints per pose, noise) | `shared/synthetic.py` (generator), `table_datasets.py`, `plot_datasets.py --approach 1`, `animate_shapes.py` | `results/1_datasets/` |
| 2 | chordal initialization: once per instance, measured and saved | `init_one.py` (one instance), `run_init.py` (all, watched), `plot_init.py`, `plot_init_compare.py`, `plot_shape_overview.py` | `results/2_chordal_init/` (saved starts in `starts/`) |
| 3 | baseline: existing solver (GN + sparse Cholesky) at every size | `solve_one.py` / `run_solvers.py` (configuration `GN-direct`), `analyze_baseline.py` | `results/3_baseline/` |
| 4 | same optimizer (GN, LM) with direct vs PCG linear solves; shared accuracy target | `solve_one.py` (one run), `run_solvers.py` (sweep), `analyze_solvers.py` | `results/4_solver_comparison/` |
| 5 | reproducibility (seeds, repeats, limits, one process per run) and analysis plots | `watchdog.py`, `analyze_solvers.py` | `results/5_analysis/` |

## Run everything

```bash
python step2_scale/table_datasets.py
python step2_scale/plot_datasets.py --approach 1
python step2_scale/animate_shapes.py
python step2_scale/run_init.py                                          # + --seed 1 / 2 for extra instances
python step2_scale/plot_init.py
python step2_scale/plot_init_compare.py
python step2_scale/plot_shape_overview.py --kind all
python step2_scale/run_solvers.py --sizes 500 1000 2000                 # 3 seeds x 3 repeats
python step2_scale/run_solvers.py --sizes 4000 8000 16000 32000 64000
python step2_scale/analyze_baseline.py
python step2_scale/analyze_solvers.py
```

**Main options of `run_solvers.py`:**
- `--kinds`, `--sizes`
- `--seeds` (`--seeds-max-n`), `--repeats` (`--repeats-max-n`)
- `--configs`: GN-direct, GN-pcg, LM-direct, LM-pcg; also `*-pcg-dummy`, `*-direct-METIS`
- `--max-iter`, `--rel-tol`, `--abs-tol`
- `--pcg-max-iter`, `--pcg-eps-rel`, `--pcg-eps-abs`
- `--mem-limit-gb`, `--timeout-min`

The sweep can be resumed: runs already `ok` are skipped.

## Other code here

- `run_one.py`, `run_scaling.py`, `plot_scaling.py`, `plot_synthetic.py`, `bench_one.py`,
  `run_bench.py`, `plot_bench.py`: the first, superseded pipeline. Its results are in
  `step2_scale/old_results/`. `bench_one.py` still provides shared helpers (memory, degree
  statistics, termination reason).
- `plot_datasets.py --approach 2` and `approach2/`: Approach 2, thinning the loop closures of the
  benchmark datasets.
