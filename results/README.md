# Results — Step 2, Approach 1: GTSAM on synthetic shapes that grow in size

**Question.** "Scale" means two things:
1. **Problem size:** how large a pose graph GTSAM can handle on one machine.
2. **Behaviour with size:** how speed and convergence change as the graph grows (iterations
   needed and cost per iteration), for different solvers.

**Approach 1.**
- Grow synthetic **sphere, torus and cube** pose graphs from about 500 to **64,000 poses**.
- Keep the *local* structure fixed: neighbour spacing, constraints per pose, noise.
- Measure GTSAM's chordal initialization and nonlinear optimization at every size.

All numbers below were computed with **GTSAM 4.3** (Python bindings):
- `InitializePose3` for the chordal start
- `GaussNewtonOptimizer` / `LevenbergMarquardtOptimizer` with sparse Cholesky or PCG linear solves

Each run was its own process, under a memory and time watchdog, on one laptop with 10 cores and
24 GB RAM.

**Presentation:** [`approach1_presentation.pptx`](approach1_presentation.pptx)

---

## The five steps

| step | folder | what we did | main result |
|---|---|---|---|
| 1 | [`1_datasets/`](1_datasets/README.md) | Generated 24 graphs: 3 shapes × 8 target sizes (500 … 64,000). Spacing, constraints per pose and noise stay constant; the shapes physically grow. | All connected. Loops per pose stay constant: sphere 2.6, torus 0.8, cube 1.55 → 1.85. |
| 2 | [`2_chordal_init/`](2_chordal_init/README.md) | Ran GTSAM's chordal initializer once per instance (48 instances incl. extra seeds). Recorded time, memory, objective. Saved the poses so every solver starts identically. | Init time grows as n^1.5 (sphere), n^1.4 (torus), **n^2.2 (cube: 27 min, 11.5 GB at 64,000)**. The start drifts from the optimum on bigger torus/cube graphs. |
| 3 | [`3_baseline/`](3_baseline/README.md) | Benchmarked the existing solver (Gauss-Newton + sparse Cholesky) at every size, recording every requested quantity. | Converges at every size in **2 (sphere) or 3 (torus, cube) iterations**. Cost explodes on the cube: 700 s and 10.8 GB at 64,000 poses. At large sizes, chordal init is the largest part of total time. |
| 4 | [`4_solver_comparison/`](4_solver_comparison/README.md) | Same optimizer (GN and LM) with sparse direct vs iterative PCG solves. Identical objective and start. Inner PCG iterations recorded. Compared against a shared accuracy target. | **504 / 504 runs reached the target.** PCG is faster at every size above 1000 poses: at 64,000 poses **306× on the cube** (2.3 s vs 700 s), 7× sphere, 1.9× torus, with 2–12× less peak memory. |
| 5 | [`5_analysis/`](5_analysis/README.md) | Reproducibility (seeds, repeats, limits, one process per run). Per-shape plots. Growth exponents. Why behaviour changes with size. | Direct solve time grows as n^1.2–1.3 on the surfaces but **n^2.0 on the cube** (fill-in). PCG grows as about n^1 everywhere; its inner iterations grow with the graph diameter. |

## Headline findings

1. **The nonlinear iteration count does not grow with size.** From the chordal start, GN and LM
   always need 2–3 iterations, for every shape and size. All the growth is in the cost *per
   iteration*, i.e. the linear solve.
2. **The direct solver's cost depends on the graph's geometry, not only its size.**
   - Sparse Cholesky grows as n^1.2–1.3 on the 2-D surfaces (sphere, torus).
   - It grows as **n^2.0 on the 3-D cube**, where elimination fill-in is far larger.
   - Peak memory grows as n^0.6–0.7 on the surfaces and **n^1.1 on the cube**.
3. **PCG scales about linearly, and its advantage grows with size.**
   - Block-Jacobi PCG time grows as about n^0.8–1.0.
   - Its inner iterations grow sub-linearly (n^0.35–0.7), which reflects the worsening
     conditioning.
   - It stops just inside the accuracy target: a relative gap of 1e-7–1e-4, where direct usually reaches
     ≤ 1e-10.
4. **Chordal initialization becomes the bottleneck.**
   - On the cube at 64,000 poses it takes 1642 s and 11.5 GB, single-threaded. That is more than
     the direct solve and about 700× the PCG solve.
   - Its starting point also drifts away from the optimum on long-loop graphs: the cube's
     objective per residual at the start rises from 1.86 to 2.86.
5. **No hard limit was reached.** All 504 runs finished under the 18 GB / 30 min limits. The
   largest single run used 12.8 GB (cube, LM-direct, 64,000 poses). We do **not** claim a maximum
   supported size.

## How to reproduce

```bash
python step2_scale/table_datasets.py; python step2_scale/plot_datasets.py --approach 1
python step2_scale/animate_shapes.py                                      # step 1
python step2_scale/run_init.py                                            # step 2
python step2_scale/plot_init.py; python step2_scale/plot_init_compare.py
python step2_scale/plot_shape_overview.py --kind all
python step2_scale/run_solvers.py --sizes 500 1000 2000                   # steps 3-4
python step2_scale/run_solvers.py --sizes 4000 8000 16000 32000 64000
python step2_scale/analyze_baseline.py                                    # step 3 tables/plots
python step2_scale/analyze_solvers.py                                     # steps 4-5
```

The code is in [`step2_scale/`](../step2_scale/README.md). Output locations are defined in
`step2_scale/paths.py`.

## Limitations

- One machine.
- Sizes above 4000 poses use one generated instance; sizes above 8000 use one timing repeat.
- Peak memory is the process's resident memory (macOS may compress memory, so very large runs can
  read lower than their true footprint).
- Results are for synthetic graphs with known noise. Real datasets (Approach 2) can behave
  differently.
