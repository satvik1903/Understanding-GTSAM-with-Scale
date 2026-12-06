# Step 2 — Chordal initialization (kept, measured and saved)

**Goal:**
- Keep GTSAM's existing chordal initializer as the starting point of every optimization.
- Measure its cost and quality at every size.
- Save its output so all compared optimizers start from exactly the same poses.

**What we ran:**
- `gtsam.InitializePose3.initialize(graph)`. This is the chordal relaxation for rotations,
  followed by GTSAM's own refinement.
- It ran **once for every instance**, each in its own process under the memory/time watchdog:
  - 24 instances at seed 0 (3 shapes × 8 sizes)
  - plus seeds 1 and 2 for sizes up to 4000 poses
  - 48 in total, all `ok`
- No ground-truth perturbation is used as a start in the main experiment.

**Code:** `step2_scale/init_one.py` (one instance), `step2_scale/run_init.py` (all, with the
watchdog).

## What is recorded (`init.csv`, one row per instance)

| quantity | columns |
|---|---|
| sizes | `n_poses`, `n_edges`, `n_loop_closures`, `n_factors` |
| runtime | `t_init_s` (the initializer only), `wall_s` (whole process) |
| memory | `mem_graph_mb` (after building the graph), `mem_peak_mb` (process peak), `mem_init_extra_mb` (added by the initializer), watchdog maximum |
| objective per residual | `init_cost_per_residual` (chordal), `odom_cost_per_residual` (odometry guess), `truth_cost_per_residual` (ground truth) |
| error vs ground truth | `init_rot_err_deg` (mean rotation error), `init_pos_rmse` |
| saved start | `init_file` → `starts/<shape>_n<target>_s<seed>_chordal.npz` |

Objective per residual = GTSAM error / (m + 1). At the optimum it is expected to be about
3(m − n + 1)/(m + 1). At the ground truth it is about 3.

**Saved starts:**
- [`starts/`](starts/) holds the 4×4 pose matrices for every instance.
- They are loaded losslessly, and reloading is checked to reproduce the same cost.
- Every solver run in steps 3–4 loads its start from here.

## Results (seed 0)

| shape | poses | init time | peak memory | chordal obj./res. | rotation error |
|---|---|---|---|---|---|
| sphere | 499 → 64,000 | 0.04 s → **74 s** | 0.13 → 5.6 GB | 2.14 → 2.19 (at the optimum) | 0.8–1.5° |
| torus | 512 → 64,082 | 0.02 s → **19 s** | 0.09 → 2.9 GB | 1.26 → **1.51** (optimum ≈ 1.34) | 5.0 → 8.9° |
| cube | 512 → 64,000 | 0.05 s → **1642 s** (27 min) | 0.12 → **11.5 GB** | 1.86 → **2.86** (optimum ≈ 1.80 → 1.95) | 3.4–9.7° |

Fitted growth of the init time: **sphere n^1.5, torus n^1.4, cube n^2.2**
(`../5_analysis/growth_exponents.md`).

**Odometry vs chordal vs ground truth at about 4000 poses** ([`init_compare.png`](init_compare.png),
[`init_compare_table.png`](init_compare_table.png)):

| shape | odometry obj./res. | odometry rot. err | chordal obj./res. | chordal rot. err | truth obj./res. |
|---|---|---|---|---|---|
| sphere | 795.9 | 34.7° | 2.18 | 1.3° | 3.00 |
| torus | 228.3 | 133.4° | 1.37 | 5.9° | 3.00 |
| cube | 1,919.1 | 128.6° | 2.06 | 5.5° | 3.00 |

## Analysis

1. **Chordal initialization is far better than odometry.** Odometry alone drifts by 35–133° of
   rotation and has an objective 100–1000× too high. The chordal start lands within a few degrees,
   close to the optimum. It is *below* the ground truth's 3.0 because the optimum fits part of the
   noise.
2. **Its cost grows faster than linearly.**
   - The initializer solves sparse linear systems over all poses, so it is limited by the same
     fill-in as a direct solver.
   - On the 3-D cube this costs n^2.2: 27 minutes and 11.5 GB at 64,000 poses, single-threaded.
   - That is more than the Gauss-Newton direct solve on the same graph (700 s, step 3) and about
     700× the PCG solve (2.3 s, step 4). At large sizes, **initialization is the bottleneck of the
     whole pipeline.**
3. **Its quality depends on loop length.**
   - The sphere start stays at the optimum at every size: it has dense, short loops, with 2.6 loop
     closures per pose.
   - On the torus and cube the start drifts further from the optimum as the graphs grow. The
     excess over the optimum rises from about 0.06 to 0.9 per residual on the cube.
   - Larger graphs have longer loops, so the relaxation's rotation error builds up over more steps
     before a loop closure corrects it.
   - The optimizer still converges in 3 iterations (step 3), but the start it gets is worse.

## Files

| file | content |
|---|---|
| `init.csv` | one row per instance (48) |
| `starts/*.npz` | the saved chordal starts |
| [`approach1_init.png`](approach1_init.png) | runtime with power-law fits, peak memory, objective per residual (chordal, truth, expected optimum), extra memory, rotation error, position RMSE vs pose count |
| [`approach1_init_table.png`](approach1_init_table.png) / `.md` / `.csv` | every instance |
| [`init_compare.png`](init_compare.png), [`init_compare_table.png`](init_compare_table.png) / `.csv` | odometry vs chordal vs truth at about 4000 poses |
| [`overview_sphere.png`](overview_sphere.png), [`overview_torus.png`](overview_torus.png), [`overview_cube.png`](overview_cube.png) | per shape: dataset growing, odometry guess, chordal start at every size, and a table |

Scripts: `step2_scale/plot_init.py`, `step2_scale/plot_init_compare.py`,
`step2_scale/plot_shape_overview.py --kind all`.
