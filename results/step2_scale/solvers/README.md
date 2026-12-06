# Step 2 — solver comparison: sparse direct vs iterative PCG linear solves

## What is compared

The same GTSAM nonlinear optimizer, with two kinds of linear solve inside each iteration:

| configuration | nonlinear optimizer | linear solve |
|---|---|---|
| `GN-direct` (the existing pipeline) | Gauss-Newton | sparse multifrontal Cholesky, COLAMD ordering (GTSAM default) |
| `GN-pcg` | Gauss-Newton | GTSAM PCG (`ITERATIVE`), block-Jacobi preconditioner |
| `LM-direct` | Levenberg-Marquardt | sparse multifrontal Cholesky, COLAMD |
| `LM-pcg` | Levenberg-Marquardt | GTSAM PCG, block-Jacobi |

What the installed GTSAM (Python bindings) supports, checked directly: linear solvers
`MULTIFRONTAL_CHOLESKY`, `MULTIFRONTAL_QR`, `SEQUENTIAL_CHOLESKY`, `SEQUENTIAL_QR`, `CHOLMOD`,
`ITERATIVE`; preconditioners `BlockJacobiPreconditionerParameters`,
`DummyPreconditionerParameters` (none); orderings `COLAMD`, `METIS`; optimizers GN, LM, Dogleg,
GNC, Riemannian staircase. Nonlinear conjugate gradient is **not** exposed in Python.
Extra configurations `*-pcg-dummy` and `*-direct-METIS` can be run with `--configs`.

**Identical problem for every configuration:** the same factor graph (same seed → same
measurements), the same gauge (prior on pose 0, σ = 1e-3) and the same initial estimate (the
chordal start saved once per instance by `init_one.py`, loaded losslessly).

Defaults: max 100 nonlinear iterations, relative/absolute error tolerance 1e-5 (GTSAM
defaults); PCG max 500 inner iterations, ε_rel = ε_abs = 1e-3 (GTSAM defaults).

## What is recorded (per run, each in its own process)

- sizes: poses n, edges m, loop closures, node-degree min/mean/median/max/std
- times: graph construction, optimization; chordal initialization from the init stage
- memory: resident and peak memory at the start, after construction, after loading the start,
  after optimization; the watchdog's sampled maximum
- **nonlinear iterations** and, separately, **inner PCG iterations** of every linear solve
  (parsed from GTSAM's PCG summary lines), how many solves hit the PCG iteration cap
- objective after every nonlinear iteration with elapsed time (`histories/`), raw log (`logs/`)
- GTSAM's termination reason (relative/absolute decrease, max iterations, objective increased,
  LM lambda limit, numerical failure); watchdog status (out of memory, timeout)

## How convergence is judged

GTSAM stops when the decrease of the objective is small. That is **not** treated as success by
itself: an inexact (PCG) step can make small decreases while still far from the optimum.

For each instance, `f_ref` = the lowest final objective reached by any configuration, and the
shared accuracy target is `f ≤ f_ref · (1 + τ)`, τ = 1e-4 (`analyze_solvers.py --tau`).

- **converged** = reached the target (time to target taken from the per-iteration history)
- **stopped early (above target)** = GTSAM's tolerance test fired but the target was not reached
- otherwise the termination / watchdog reason is reported

## Reproducibility

Seeds (`--seeds`, extra seeds up to `--seeds-max-n`), repeats (`--repeats` up to
`--repeats-max-n`), solver settings, memory limit (`--mem-limit-gb`, default 18 GB of 24) and
per-run time limit (`--timeout-min`) are all command-line options of `run_solvers.py`. The
sweep is resumable: runs already in `runs.csv` with status `ok` are skipped.

## Why behaviour can change with size even though the local rules are fixed

The generators keep the *local* structure constant (step length, spacing, loop closures per pose,
noise). Two *global* properties still change with n:

1. **Conditioning of the linear systems.** The Gauss-Newton matrix JᵀΣ⁻¹J is a weighted graph
   Laplacian (in 6-D blocks). Its smallest non-zero eigenvalue is set by how well the whole
   graph is connected, i.e. by its diameter and algebraic connectivity, not by the local degree.
   A bigger sphere/torus/cube with the same local spacing has a longer diameter (∝ √n on the
   2-D surfaces, ∝ ∛n in the cube), so its condition number grows with n. Direct Cholesky does
   not care about conditioning for its cost, but its **fill-in** depends on the separators of
   the graph (≈ √n on a surface, ≈ n^(2/3) in a 3-D grid), which is why the cube's time and
   memory grow faster. PCG with a block-Jacobi (purely local) preconditioner **does** feel the
   conditioning: its inner iteration count grows with the graph diameter.
2. **Quality of the chordal start.** The chordal relaxation solves the rotations globally and
   then projects to SO(3); its error comes from accumulated noise along long loops. With more
   poses the loops are longer, so the start can drift further from the optimum (seen in the
   init stage: the cube's objective per residual at the start rises from 1.86 to 2.53 between
   512 and 32,768 poses, while the sphere's stays at the optimum). A worse start means more
   nonlinear iterations, or a larger first step for the linear solver.

So a change of iteration counts or time per iteration with n does not mean the generator
changed — it is a global effect of size.

## Limitations

- One machine (10 cores, 24 GB RAM, 3 GB swap); times include Python process start-up only in
  `wall_s`, not in the phase times.
- Extra seeds and repeated timings only up to the configured sizes; large instances are single
  runs.
- A memory or time limit that stops a run is reported as that limit on this machine, not as a
  maximum size GTSAM supports.
