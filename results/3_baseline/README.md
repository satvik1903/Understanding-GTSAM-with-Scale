# Step 3 — Benchmark of the existing solver (baseline)

**Goal:** before adding methods, run the existing pipeline over all sizes and record everything
about its cost and convergence.

**The existing pipeline:** **Gauss-Newton** with GTSAM's default linear solver, **sparse
multifrontal Cholesky** with COLAMD ordering.
- Defaults: at most 100 iterations, relative/absolute error tolerance 1e-5.
- It starts from the saved chordal start of step 2.
- In the sweep this is the configuration `GN-direct`. Its runs live in
  `../4_solver_comparison/runs.csv`, together with the other configurations, so the baseline and
  the comparisons share identical inputs.

**Runs:**
- 3 shapes × 8 sizes.
- Seeds 0, 1, 2 up to 4000 poses.
- 3 timing repeats up to 8000 poses.
- 1 run above that.
- 126 baseline runs in total, each in its own process.

## What is recorded (per run)

| requested quantity | where |
|---|---|
| pose count, edge count, degree statistics | `n_poses`, `n_edges`, `n_loop_closures`, `deg_min/mean/median/max/std` |
| graph construction time and memory | `t_construction_s`; `rss_after_construction_mb` (and `rss_start_mb` before it) |
| chordal initialization time | `t_init_s` from `../2_chordal_init/init.csv`, joined per instance |
| nonlinear optimization time | `t_opt_s` |
| total construction + initialization + optimization | `t_total_s` (this folder's table, `../4_solver_comparison/summary.csv`) |
| peak memory and memory at phase boundaries | `peak_process_mb`; `rss_*` / `peak_*` at start, after construction, after loading the start, after optimization; watchdog sampled maximum |
| nonlinear iterations, objective vs time | `iterations`; `../4_solver_comparison/histories/<run>.json` (objective and elapsed time after every iteration) |
| initial and final objective per residual | `init_objective_per_residual`, `final_objective_per_residual` (+ expected optimum) |
| termination reason, numerical failures, timeouts, memory limits | `termination` (GTSAM's stopping rule), watchdog `status` |
| ground-truth pose error (synthetic data has truth) | `pos_rmse_vs_truth` |

## Results

[`baseline_table.png`](baseline_table.png) / [`.md`](baseline_table.md) / [`.csv`](baseline_table.csv)
(medians over repeats and seeds), and [`baseline.png`](baseline.png):

| shape | poses | GN time | chordal init | total time | peak memory | iterations | obj./res. initial → final |
|---|---|---|---|---|---|---|---|
| sphere | 499 | 0.026 s | 0.045 s | 0.28 s | 0.11 GB | 2 | 2.191 → 2.189 |
| sphere | 64,000 | 17.5 s | 74 s | 94 s | 4.2 GB | 2 | 2.192 → 2.179 |
| torus | 512 | 0.020 s | 0.021 s | 0.08 s | 0.09 GB | 3 | 1.355 → 1.346 |
| torus | 64,082 | 7.0 s | 19 s | 27 s | 1.5 GB | 3 | 1.506 → 1.345 |
| cube | 512 | 0.043 s | 0.052 s | 0.13 s | 0.10 GB | 3 | 1.864 → 1.804 |
| cube | 64,000 | **700 s** | **1642 s** | **2344 s** (39 min) | **10.8 GB** | 3 | 2.859 → 1.948 |

- **Termination:** every one of the 126 runs stopped with *"converged: relative decrease ≤ 1e-5"*.
- **Failures:** there were no numerical failures, timeouts or memory-limit kills. Step 4 confirms
  that every run actually reached the shared accuracy target.
- **Final objectives** match the expected optimum 3(m−n+1)/(m+1) at every size.

## Analysis

1. **The iteration count does not grow with size.** GN needs 2 iterations on the sphere and 3 on
   the torus and cube, at every size from 500 to 64,000 poses, even though the cube's start gets
   worse (step 2). Starting from the chordal estimate, GN is inside its fast-convergence region,
   so all growth in cost is **per iteration**: the sparse Cholesky factorization.
2. **The cost per iteration depends on the graph's geometry.**
   - GN time grows as **n^1.29 (sphere)** and **n^1.18 (torus)**: these are 2-D surfaces with
     small separators, about √n.
   - On the 3-D cube it grows as **n^2.01**, with separators of about n^(2/3) and much more
     fill-in.
   - Peak memory follows the same pattern: n^0.74 sphere, n^0.60 torus, **n^1.11 cube**. The cube
     at 64,000 poses needs 10.8 GB, against 4.2 GB for the sphere, which has *more* edges.
3. **Chordal initialization dominates the total time at large sizes.** Chordal init is 79 % of the
   sphere's total time at 64,000 poses, 69 % for the torus and 70 % for the cube. Graph
   construction (Python) is negligible except at the smallest sizes.
4. **Accuracy vs truth.**
   - Final position RMSE is about 0.2–2 for the torus and cube (step 0.075 and 1).
   - It is larger for the sphere (1–14). Its translation noise is much larger (σ = 1.0 per 7.9
     step), and drift over its long paths grows with the radius.
   - The objective per residual stays at the expected optimum, so this is the noise of the
     problem, not a solver failure.
5. **Size limit:** none was reached. The largest baseline run (cube, 64,000 poses) used 10.8 GB
   of the 18 GB limit and 12 of the 30 minutes. Extrapolating the fitted trends (not measured),
   the next doubling of the cube would take about 45 minutes and more than 20 GB with the direct
   solver, which is close to this laptop's memory.

Script: `step2_scale/analyze_baseline.py`.
