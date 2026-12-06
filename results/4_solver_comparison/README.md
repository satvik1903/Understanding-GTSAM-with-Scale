# Step 4 — Solver comparison: sparse direct vs iterative PCG linear solves

**Goal:** compare the **same nonlinear optimizer** with two kinds of linear solve inside each
iteration, on identical problems, and judge convergence against a shared accuracy target, not
just by GTSAM's stopping rule.

## What our GTSAM supports (checked in the installed 4.3 Python bindings)

- **Linear solvers:** `MULTIFRONTAL_CHOLESKY`, `MULTIFRONTAL_QR`, `SEQUENTIAL_CHOLESKY`,
  `SEQUENTIAL_QR`, `CHOLMOD`, `ITERATIVE` (preconditioned conjugate gradient, PCG)
- **Preconditioners:** block-Jacobi, none
- **Orderings:** COLAMD, METIS
- **Optimizers:** Gauss-Newton, Levenberg-Marquardt, Dogleg, GNC
- Nonlinear conjugate gradient is **not** exposed in Python.

## Configurations

| | sparse direct (multifrontal Cholesky, COLAMD) | iterative PCG (block-Jacobi) |
|---|---|---|
| **Gauss-Newton** | `GN-direct` (= the step 3 baseline) | `GN-pcg` |
| **Levenberg-Marquardt** | `LM-direct` | `LM-pcg` |

- **Identical objective:** the same seed gives the same measurements, and the gauge is the same
  (prior on pose 0).
- **Identical initial estimate:** the saved chordal start from step 2, loaded losslessly.
- **Settings (GTSAM defaults):** at most 100 nonlinear iterations, relative/absolute tolerance
  1e-5; PCG at most 500 inner iterations, ε_rel = ε_abs = 1e-3.
- **Inner PCG iterations** are recorded **separately** from nonlinear iterations.
  - GTSAM prints one PCG summary per linear solve, and an iteration hook writes a marker after
    every nonlinear iteration.
  - Each inner count is therefore attributed to its nonlinear iteration (`histories/*.json`).
  - Also recorded: totals, the maximum, and how many solves hit the 500 cap.

## How convergence is judged

GTSAM stops when the objective's decrease is small. **That alone is not treated as success**,
because an inexact PCG step can make small decreases while still far from the optimum.

- `f_ref` = the lowest final objective reached by **any** configuration on that instance (same
  shape, size and seed).
- **Shared accuracy target:** `f ≤ f_ref · (1 + τ)`, with τ = 1e-4.
- Outcomes:
  - **converged**: the run reached the target
  - **stopped early (above target)**: GTSAM's tolerance fired, but the target was not reached
  - otherwise GTSAM's or the watchdog's reason
- **Time to target:** the elapsed optimization time of the first iterate at or below the target,
  read from the per-iteration history. It is compared alongside the final objective.

## Results

**504 runs:** 4 configurations × 3 shapes × 8 sizes, with seeds and repeats as in step 3.
- **All 504 finished, and all 504 reached the shared target.**
- None stopped early, and there were no failures, timeouts or memory kills.

At the largest size (medians; tables per shape in `solvers_<shape>_table.png`):

| shape, n | config | nonlinear it. | inner PCG it. | opt. time | time to target | peak memory | final gap to f_ref |
|---|---|---|---|---|---|---|---|
| sphere 64,000 | GN-direct | 2 | — | 17.5 s | 8.9 s | 4.15 GB | 0 |
| | GN-pcg | 2 | 394 | **2.5 s** | **1.8 s** | **1.07 GB** | 2.8e-6 |
| | LM-direct | 2 | — | 17.5 s | 9.0 s | 4.23 GB | 4.9e-7 |
| | LM-pcg | 2 | 393 | 2.6 s | 1.8 s | 1.19 GB | 2.8e-6 |
| torus 64,082 | GN-direct | 3 | — | 7.0 s | 4.7 s | 1.48 GB | 3.5e-11 |
| | GN-pcg | 3 | 1166 | **3.7 s** | **3.0 s** | **0.66 GB** | 3.3e-6 |
| | LM-direct | 3 | — | 7.2 s | 4.8 s | 1.55 GB | 0 |
| | LM-pcg | 3 | 1165 | 4.1 s | 3.4 s | 0.76 GB | 3.3e-6 |
| cube 64,000 | GN-direct | 3 | — | 700 s | 469 s | 10.8 GB | 0 |
| | GN-pcg | 3 | 360 | **2.3 s** | **1.9 s** | **0.87 GB** | 6.5e-7 |
| | LM-direct | 3 | — | 688 s | 459 s | 12.8 GB | 8.2e-11 |
| | LM-pcg | 3 | 360 | 2.7 s | 2.3 s | 0.98 GB | 6.5e-7 |

**Speed-up of PCG over direct** (GN, optimization time / time to target):

| poses ≈ | 500 | 1000 | 2000 | 4000 | 8000 | 16000 | 32000 | 64000 |
|---|---|---|---|---|---|---|---|---|
| sphere | 1.4 / 1.1 | 2.0 / 1.6 | 3.0 / 2.4 | 3.4 / 2.7 | 4.0 / 2.9 | 4.9 / 3.4 | 5.2 / 3.4 | **7.0 / 5.1** |
| torus | 1.1 / 0.8 | 0.9 / 0.6 | 1.1 / 0.7 | 1.5 / 0.9 | 1.9 / 1.1 | 1.9 / 1.9 | 1.9 / 1.4 | **1.9 / 1.6** |
| cube | 1.3 / 0.8 | 2.7 / 1.2 | 6.5 / 4.0 | 13 / 8.2 | 38 / 53 | 75 / 109 | 168 / 131 | **306 / 241** |

## Analysis

1. **The same nonlinear iterations, a different cost per iteration.** All four configurations use
   the same number of nonlinear iterations at every size (2 sphere, 3 torus/cube). The linear
   solve's inexactness never costs an extra GN/LM iteration here, so the whole difference is the
   cost of each linear solve.
2. **PCG wins more as the graph grows, and wins hugely in 3-D.**
   - The direct solver pays for fill-in. On the cube that cost grows as n^2.
   - PCG only does sparse matrix-vector products, about n per inner iteration.
   - At 64,000 poses, PCG is **306× faster on the cube**, 7× on the sphere and 1.9× on the torus,
     with **2–12× less memory**.
3. **The torus is where direct stays competitive.**
   - The torus is a thin ring with few loop closures (0.8 per pose), so direct Cholesky has
     little fill-in.
   - It is also the worst-conditioned shape for PCG: inner iterations reach 1166 at 64,000 poses.
   - Up to 4000 poses, direct reaches the target *sooner* (time-to-target ratio < 1).
   - At 32,000 and 64,000 poses, 1–2 of the 3 PCG solves **hit the 500-iteration cap**, so they
     returned inexact steps. GN still reached the target in 3 iterations, but this is where PCG
     starts to struggle.
4. **Final objective vs time to target.**
   - Direct solves usually polish the optimum to ≤ 1e-10. LM-direct on the sphere stopped at
     5e-7 after 2 iterations.
   - PCG stops 1e-7–1e-4 above `f_ref`, inside the τ = 1e-4 target, because its inner tolerance
     is 1e-3.
   - Comparing **time to target** instead of total time removes the iteration where direct only
     polishes digits. The speed-ups stay large on the sphere and cube, and become about 1.5× on
     the torus.
5. **GN vs LM.**
   - LM takes the same steps as GN from the chordal start, because no step is ever rejected.
   - It costs up to 11 % more time, for its damping bookkeeping.
   - LM-direct used the most memory of any run: 12.8 GB, cube, 64,000 poses.

## Files

| file / folder | content |
|---|---|
| `runs.csv` | one row per run: every recorded quantity (see the step 3 README for the column list) |
| `summary.csv` | medians per shape, size and configuration, including time to target, gap to `f_ref`, outcome |
| `solvers_sphere_table.png`, `solvers_torus_table.png`, `solvers_cube_table.png` (+ `.md`) | per-shape tables |
| `histories/<run>.json` | objective, elapsed time and inner PCG iterations after every nonlinear iteration |
| `logs/<run>.log` | GTSAM's raw output (PCG summaries) with iteration markers |

The plots are in `../5_analysis/`.

Scripts: `step2_scale/solve_one.py` (one run), `step2_scale/run_solvers.py` (sweep),
`step2_scale/analyze_solvers.py` (target, tables, plots).
