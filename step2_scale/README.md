# Step 2 — Scaling, Approach 1: synthetic shapes growing in size

"Scale" means two things here:

1. **Problem size:** how large a pose graph GTSAM can handle on this machine before time or
   memory runs out.
2. **Behaviour with size:** how the solver's speed and convergence change as the problem grows,
   for example how many iterations it needs and what each iteration costs, for different
   solvers.

Approach 1 answers both questions on synthetic sphere, torus and cube graphs. They are grown from
about 500 to 64,000 poses while the **local** structure stays fixed.

All results are in `results/step2_scale/`. Each step below lists its scripts, what it records,
and where the output goes.

---

## Step 1 — Generate growing datasets (`shared/synthetic.py`)

The number of poses increases while three things stay about the same: the spacing between
neighbours, the constraints per pose, and the measurement noise.

| shape | how it grows | spacing kept by | loop closures |
|---|---|---|---|
| **cube** | 3-D grid, L×L×L, grown along all three axes; serpentine odometry | grid step = 1 | neighbour pairs by dict lookup (no all-pairs search) |
| **torus** | more samples in both surface directions (poses per turn × turns); major/minor radius ratio kept at 5.0 / 1.2 | radii enlarged in proportion to the samples per turn | (i, i + poses per turn), plus a wrap from the last winding to the first |
| **sphere** | uniform spiral on the surface (constant step 7.9, constant gap between turns 7.06) | radius R = √(n·h·d / 4π) grows with n | k-d tree, up to 3 nearest earlier poses within 1.6× spacing |

- Target sizes are 500, 1000, 2000, 4000, 8000, 16000, 32000 and 64000. Structured grids use the
  nearest feasible count, and the actual count is recorded:
  - cube: 8³ … 40³, i.e. 512 … 64,000
  - torus: 512 … 64,082
  - sphere: 499 … 64,000
- Loop closures per pose stay about constant:
  - sphere: about 2.6
  - torus: about 0.8
  - cube: 1.55 → 1.85 (fewer boundary nodes as the cube grows)
- Noise σ_rot / σ_trans stays the same at every size:
  - sphere: 1/√4000 rad and 1.0
  - torus and cube: 0.05 rad and 0.1
- Every graph is connected and has the same gauge, a prior on pose 0 with σ = 1e-3.
- Size is not faked: coordinates are not just multiplied, and disconnected copies are not
  duplicated.
- Seeds can be set with `make_synthetic(kind, n, seed=...)`.

**Figures:**
- `results/step2_scale/approach1_datasets.png`: every size at a common scale per shape
- `results/step2_scale/rotating_{sphere,torus,cube}.gif`: rotating 3-D views at about 4000 poses
- Scripts: `plot_datasets.py`, `animate_shapes.py`

## Step 2 — Chordal initialization, kept and saved (`init_one.py`, `run_init.py`)

- The existing chordal initializer, `gtsam.InitializePose3.initialize`, runs once for every
  instance (shape × size × seed), each in its own process under the watchdog.
- Recorded per instance:
  - initialization runtime
  - graph memory, peak memory and extra memory used by the initializer
  - objective per residual: chordal, odometry and ground truth
  - rotation and position error against ground truth
- The initialized poses are saved losslessly as 4×4 matrices in
  `results/step2_scale/init/<shape>_n<target>_s<seed>_chordal.npz`. Reloading is checked to
  reproduce the same cost.
- **Every optimizer starts from this saved file, so all compared runs start identically.**
  Ground-truth perturbations are not used in the main experiment.

| output | content |
|---|---|
| `init/init.csv` | one row per instance |
| `init/approach1_init.png`, `approach1_init_table.png/.md/.csv` | init time, memory, objective, errors vs size (`plot_init.py`) |
| `init/init_compare.png`, `init_compare_table.png` | odometry vs chordal vs ground truth at about 4000 poses (`plot_init_compare.py`) |
| `init/overview_{sphere,torus,cube}.png` | per shape: the dataset growing, the odometry guess, the chordal start, and a table (`plot_shape_overview.py`) |

```bash
python step2_scale/run_init.py            # all shapes, all target sizes, seed 0
```

## Step 3 — Benchmark the existing solver first (baseline = `GN-direct`)

- The existing pipeline is **Gauss-Newton with GTSAM's default sparse multifrontal Cholesky
  (COLAMD)**.
- It runs over all sizes as configuration `GN-direct` of the solver sweep (`solve_one.py`).
  It uses the same saved chordal start as every other configuration, one process per run.
- `bench_one.py` / `run_bench.py` are the first standalone version of this baseline. The sweep
  replaced them, so that the baseline and the comparisons share runs and starts.

Recorded for every run, in `results/step2_scale/solvers/runs.csv`:

| quantity | column(s) |
|---|---|
| pose count, edge count, loop closures | `n_poses`, `n_edges`, `n_loop_closures` |
| node-degree statistics | `deg_min/mean/median/max/std` |
| graph construction time and memory | `t_construction_s`, `rss/peak_after_construction_mb` |
| chordal initialization time | from `init/init.csv` (Step 2), joined per instance |
| nonlinear optimization time | `t_opt_s` |
| total construction + initialization + optimization time | `total time` column in `solvers_<shape>_table`, `t_total_s` in `summary.csv` |
| peak process memory, memory at phase boundaries | `peak_process_mb`; `rss_*/peak_*` at start / after construction / after loading the start / after optimization; watchdog sampled maximum |
| nonlinear iterations, objective vs time history | `iterations`; `histories/<run_id>.json` (objective and elapsed time after every iteration) |
| initial and final objective per residual | `init_/final_objective_per_residual`, plus the expected optimum 3(m−n+1)/(m+1) |
| termination reason, numerical failures | `termination`: relative/absolute decrease, max iterations, LM lambda limit, numerical failure |
| timeouts and memory limits | `status` from the watchdog: out of memory, timeout, skipped after a smaller size was killed |
| ground-truth error (available, synthetic) | `pos_rmse_vs_truth` |

## Step 4 — Solver comparison: sparse direct vs iterative PCG (`solve_one.py`, `run_solvers.py`)

What the installed GTSAM 4.3 Python bindings support, checked directly:

- **Linear solvers:** `MULTIFRONTAL_CHOLESKY/QR`, `SEQUENTIAL_CHOLESKY/QR`, `CHOLMOD`, `ITERATIVE`
  (PCG)
- **Preconditioners:** block-Jacobi, none
- **Orderings:** COLAMD, METIS
- **Optimizers:** GN, LM, Dogleg, GNC
- Nonlinear conjugate gradient is **not** exposed in Python.

The priority is the **same nonlinear optimizer** with a direct vs a PCG linear solve:

| configuration | nonlinear | linear solve |
|---|---|---|
| `GN-direct` (baseline) | Gauss-Newton | multifrontal Cholesky, COLAMD |
| `GN-pcg` | Gauss-Newton | PCG, block-Jacobi |
| `LM-direct` | Levenberg-Marquardt | multifrontal Cholesky, COLAMD |
| `LM-pcg` | Levenberg-Marquardt | PCG, block-Jacobi |

Optional: `*-pcg-dummy` (no preconditioner) and `*-direct-METIS`, via `--configs`.

**The objective and the initial estimate are identical in every configuration:**
- same seed, so the same measurements
- same gauge
- same saved chordal start

**Settings:**
- Nonlinear: max 100 iterations, rel/abs tolerance 1e-5 (GTSAM defaults).
- PCG: max 500 inner iterations, ε = 1e-3 (GTSAM defaults).

**Inner PCG iterations are recorded separately from nonlinear iterations.**
- GTSAM prints one PCG summary per linear solve.
- An iteration hook writes markers to the same log, so every inner count is attributed to its
  nonlinear iteration.
- Recorded: `inner_pcg_total`, `inner_pcg_max`, `inner_pcg_hit_max`, and per iteration in
  `histories/`.

**Early termination is not counted as convergence by itself** (`analyze_solvers.py`).
- For each instance, `f_ref` is the lowest final objective reached by any configuration.
- The shared accuracy target is f ≤ f_ref·(1 + τ), with τ = 1e-4 (`--tau`).
- Outcomes:
  - **converged**: the run reached the target
  - **stopped early (above target)**: GTSAM's tolerance test fired above the target
  - otherwise the termination or watchdog reason
- The comparison uses the **time to the shared target**, read from the per-iteration history,
  as well as the final objective and the gap to `f_ref`.

## Step 5 — Reproducibility and analysis

**Configurable** (command-line options of `run_solvers.py` / `run_init.py`):
- seeds: `--seeds`, with extra seeds only up to `--seeds-max-n`
- solver settings: `--max-iter`, `--rel-tol`, `--abs-tol`, `--pcg-max-iter`, `--pcg-eps-rel/abs`,
  `--configs`
- time limit: `--timeout-min`
- memory limit: `--mem-limit-gb`, default 18 GB of 24

**Each benchmark runs in a separate process** under `watchdog.py`:
- It samples RSS every 0.25 s and kills the run at the memory or time limit.
- The per-iteration log is written while the run is going, so a killed run keeps its history.

**Repeats and multiple instances:**
- 3 timing repeats up to 8000 poses.
- 3 generated instances (seeds 0, 1, 2) up to 4000 poses.
- Larger sizes: seed 0, one run.
- The sweep can be resumed: runs already `ok` in `runs.csv` are skipped.

**Plots, separately for cube, torus and sphere** (`results/step2_scale/solvers/solvers_<shape>.png`):

| requested plot | panel |
|---|---|
| peak memory vs pose count | "peak process memory" |
| initialization and optimization time vs pose count | "initialization and optimization time" (chordal init in black, optimization per configuration, band = repeats/seeds) |
| nonlinear iterations vs pose count | "nonlinear iterations" (+ "inner PCG iterations" panel) |
| objective vs elapsed optimization time | bottom row, relative gap to `f_ref` vs time at 3 sizes, with the target τ |
| final objective per residual vs pose count | "final objective per residual" with the expected optimum |
| (also) time to the shared accuracy target | "time to shared accuracy target" |

Tables: `solvers_<shape>_table.png/.md` and `summary.csv`, with medians per (shape, size,
configuration).

### Why behaviour can change with size although the local rules are fixed

The generators fix the *local* structure. Two *global* properties still change with n:

1. **Conditioning.**
   - The Gauss-Newton matrix JᵀΣ⁻¹J is a weighted graph Laplacian. Its smallest non-zero
     eigenvalue depends on the whole graph: its diameter, not the local degree.
   - The diameter grows like √n on the sphere and torus surfaces and like ∛n in the cube, so the
     condition number grows with n.
   - PCG with a local (block-Jacobi) preconditioner feels this directly: its inner iterations
     grow with size.
   - A direct Cholesky solve does not depend on conditioning. Its cost follows **fill-in**,
     which is set by the graph's separators: about √n on a surface and about n^(2/3) in a 3-D
     grid. This is why the cube's direct solve grows fastest.
2. **Chordal start quality.**
   - The chordal relaxation's error builds up along long loops, and bigger graphs have longer
     loops.
   - In the measurements, the cube start's objective per residual rises from 1.86 (512 poses)
     to 2.53 (32,768). The torus start rises from 1.26 to 1.51. The sphere start stays at the
     optimum, about 2.19.
   - A worse start means more nonlinear iterations, or larger steps for the linear solver.

---

## How to run everything (Approach 1)

```bash
python step2_scale/run_init.py                                   # Step 2: chordal starts
python step2_scale/run_solvers.py --sizes 500 1000 2000          # Steps 3-4: small sweep
python step2_scale/run_solvers.py --sizes 4000 8000 16000 32000 64000   # extend
python step2_scale/analyze_solvers.py                            # Step 5: plots + tables
python step2_scale/plot_init.py; python step2_scale/plot_init_compare.py
python step2_scale/plot_shape_overview.py --kind all
```

Solver-comparison details: [`results/step2_scale/solvers/README.md`](../results/step2_scale/solvers/README.md).
