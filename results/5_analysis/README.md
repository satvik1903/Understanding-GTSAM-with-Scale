# Step 5 — Reproducibility and analysis

## Reproducibility

| requirement | how it is met |
|---|---|
| configurable seeds | `run_solvers.py --seeds` (default 0 1 2; extra seeds only up to `--seeds-max-n`, default 4000); `run_init.py --seed`; `make_synthetic(kind, n, seed)` |
| configurable solver settings | `--configs`, `--max-iter`, `--rel-tol`, `--abs-tol`, `--pcg-max-iter`, `--pcg-eps-rel`, `--pcg-eps-abs` |
| time limits | `--timeout-min` per run (30 min default) |
| memory limits | `--mem-limit-gb` (18 GB of 24 by default) |
| separate process per benchmark | every initialization and every solver run is its own Python process, started by `watchdog.py`. It samples resident memory every 0.25 s and kills the run at the limit. The run's log is written while it runs, so a killed run keeps its history. |
| repeated timings | 3 repeats up to 8000 poses (`--repeats`, `--repeats-max-n`); medians are reported, and the plots show the min–max band |
| multiple generated instances | 3 seeds (different noise and kept loop closures) up to 4000 poses |
| resumable | runs already `ok` in `runs.csv` are skipped. A re-run of the same run supersedes the earlier attempt in the analysis. |

**Totals:**
- 48 chordal initializations
- 504 solver runs
- 552 processes, all finished with status `ok`
- None hit the memory or time limit, so **no maximum supported size is claimed**.

## Plots (separately for cube, torus and sphere)

`solvers_sphere.png`, `solvers_torus.png` and `solvers_cube.png` each hold every requested plot:

| requested plot | panel |
|---|---|
| peak memory vs pose count | top left |
| initialization and optimization time vs pose count | top middle (chordal init in black; optimization per configuration with the repeat/seed band) |
| nonlinear iterations vs pose count | middle left (+ inner PCG iterations, middle) |
| objective vs elapsed optimization time | bottom row: relative gap to `f_ref` vs time, at the smallest, a middle and the largest size, with the target τ |
| final objective per residual vs pose count | middle right, with the expected optimum 3(m−n+1)/(m+1) |
| also: time to the shared accuracy target | top right |

The cross-shape summary is in [`scaling_overview.png`](scaling_overview.png):
- direct vs PCG time
- PCG speed-up
- direct vs PCG memory
- inner PCG iterations
- chordal init time
- final gap to `f_ref`

[`growth_exponents.png`](growth_exponents.png) / `.md` / `.csv` holds the fitted power laws.

## Growth with size (fitted y ∝ n^k over 500 … 64,000 poses)

| shape | chordal init time | GN-direct time | GN-PCG time | GN-direct peak memory | GN-PCG peak memory | inner PCG iterations | nonlinear iterations | PCG speed-up at 64k |
|---|---|---|---|---|---|---|---|---|
| sphere | n^1.53 | n^1.29 | n^0.99 | n^0.74 | n^0.47 | n^0.66 | 2 | 7.0× |
| torus | n^1.41 | n^1.18 | n^1.02 | n^0.60 | n^0.41 | n^0.67 | 3 | 1.9× |
| cube | n^2.20 | n^2.01 | n^0.84 | n^1.11 | n^0.48 | n^0.35 | 3 | 306× |

## Why behaviour changes with size even though the local rules are fixed

The generators fix the **local** structure: step, spacing, loop closures per pose, noise (step 1).
Two **global** properties still change as n grows.

### 1. Conditioning of the linear systems

- The Gauss-Newton matrix JᵀΣ⁻¹J is a **weighted graph Laplacian** in 6×6 blocks.
- Its largest eigenvalue is set locally, by degree and noise, which are constant.
- Its smallest non-zero eigenvalue is set **globally**, by how well the whole graph is connected
  (algebraic connectivity). That shrinks as the graph's diameter grows: ∝ √n on the sphere and
  torus surfaces, ∝ ∛n in the cube.
- So the **condition number grows with n** even though every pose looks the same locally.

How each solver reacts:
- **PCG with block-Jacobi** is a purely local preconditioner, so it feels this directly. Its
  inner iterations grow as n^0.66 on the surfaces, close to the √n diameter. On the cube they grow
  only as n^0.35, close to ∛n.
- The **torus** is the worst case: a thin ring with few loop closures, so poor connectivity. It
  needs 1166 inner iterations at 64,000 poses, and some solves hit the 500-iteration cap.
- **Direct Cholesky** does not care about conditioning. Its cost follows **fill-in**, set by the
  graph's separators: about √n for a surface, about n^(2/3) for a 3-D grid. That is why the
  direct solve grows as n^1.2–1.3 on the surfaces and **n^2.0 on the cube**, with memory
  n^0.6–0.7 vs n^1.1.

The two kinds of solver are hurt by *different* global properties.

### 2. Quality of the chordal initialization

- The chordal relaxation solves for all rotations at once and then projects them to SO(3). Its
  error builds up along long loops before a loop closure corrects it.
- Bigger graphs have longer loops, so the start moves away from the optimum:
  - **cube:** objective per residual at the start 1.86 → 2.86, against an optimum of about
    1.80 → 1.95
  - **torus:** 1.26 → 1.51, against about 1.34
  - **sphere:** stays at the optimum, about 2.19. Its loops are short and dense, 2.6 per pose.
- The chordal solve itself also gets expensive (n^2.2 on the cube), because it is a direct solve
  with the same fill-in.

**Effect measured here:**
- In this range of sizes the worse start did **not** cost extra nonlinear iterations: GN/LM stay
  at 2–3 iterations.
- It may make the first linear solve harder (a longer first step), but that effect was not
  isolated here.
- It makes the chordal stage the dominant cost: 70–79 % of the baseline's total time at 64,000
  poses.

### Summary

As the graph grows with fixed local rules:
- the **number of nonlinear iterations stays constant** (2–3)
- the **cost per iteration** grows by different amounts for different linear solvers, set by
  geometry (2-D vs 3-D) and connectivity
- **chordal initialization** gets both slower and less accurate on long-loop graphs

## Limitations

- **One machine:** 10 cores, 24 GB RAM. GTSAM's chordal initializer ran single-threaded.
- **Few runs at large sizes:** above 4000 poses only seed 0; above 8000 poses a single timing
  run.
- **Memory measurement:** peak memory is the process's resident set size. macOS memory
  compression can make the largest runs read lower than their true footprint; the cube's direct
  peak is similar at 32,768 and 64,000 poses.
- **No limit reached:** no run hit the 18 GB / 30 min limits. The largest was 12.8 GB and 39
  minutes of total pipeline time. These are measurements on this machine, not GTSAM's maximum.
- **Synthetic data:** the noise is known and Gaussian, with no outliers. Approach 2 (benchmark
  datasets with loop closures removed) tests real geometry.

Script: `step2_scale/analyze_solvers.py`.
