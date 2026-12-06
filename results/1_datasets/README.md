# Step 1 — Growing synthetic datasets

**Goal:** increase the number of poses while keeping the neighbour spacing, the constraints per
pose and the measurement noise about constant. The graph should get *bigger*, not denser or less
noisy.

**Code:** `shared/synthetic.py` (`make_synthetic(kind, n, seed)`)

## How each shape grows

| shape | growth rule | what keeps the spacing constant | loop closures |
|---|---|---|---|
| **cube** | 3-D grid L×L×L, grown along all three axes (8³ … 40³); serpentine odometry through the grid | grid step = 1 | each pose to its grid neighbours, found by index lookup (no all-pairs search); kept with probability 0.96 |
| **torus** | more samples in **both** surface directions: poses per turn and number of turns both scale as √n | the major/minor radius ratio is kept (5.0 / 1.2), and both radii grow with the samples per turn, so the step stays about 0.075 | pose i to pose i + (poses per turn) on the next winding, plus a wrap from the last winding to the first; probability 0.81 |
| **sphere** | spiral with constant step h = 7.9 along the path and constant gap d = 7.06 between turns | radius R = √(n·h·d / 4π) grows with n | k-d tree query; each pose links to up to 3 nearest earlier poses within 1.6 × spacing |

What stays the same at every size:
- **Noise:** sphere σ_rot = 1/√4000 rad, σ_trans = 1.0; torus and cube σ_rot = 0.05 rad,
  σ_trans = 0.1.
- **Gauge:** a prior on pose 0 with σ = 1e-3.
- **Connected graph:** the odometry chain visits every pose.
- **Starting guess for comparison:** odometry, i.e. chaining the noisy relative measurements.

Size is never faked: we don't multiply coordinates, and we don't duplicate disconnected copies.

## Results

[`datasets_table.png`](datasets_table.png) / [`.md`](datasets_table.md) / [`.csv`](datasets_table.csv) (seed 0):

| shape | target sizes → actual poses n | edges m at largest | loops / pose | mean degree | step | extent |
|---|---|---|---|---|---|---|
| sphere | 499, 999, 1999, 4000, 8000, 16000, 32000, 64000 | 234,039 | 2.61–2.66 | 7.2–7.3 | 7.9 (constant) | 94 → 1066 |
| torus | 512, 990, 2016, 4005, 7938, 15931, 31878, 64082 | 116,076 | 0.77–0.81 | 3.5–3.6 | 0.076 (constant) | 4.0 → 44.4 |
| cube | 512, 1000, 2197, 4096, 8000, 15625, 32768, 64000 | 182,292 | 1.55 → 1.85 | 5.1 → 5.7 | 1 (constant) | 7 → 39 |

Observations:
- The **local** structure is constant:
  - The step length and loops per pose don't change for the sphere and torus.
  - The **physical size** grows: about √n for the surfaces, ∛n for the cube.
- The cube's loops per pose rise slowly, from 1.55 to 1.85. A larger fraction of its poses are
  interior, and interior poses have 6 neighbours where boundary poses have fewer. This is a
  property of grids, not a change in the generation rule.
- The grids use the nearest feasible count to each target, and the actual counts are recorded
  everywhere: cube L³, torus (poses per turn) × turns.
- Extra instances with seeds 1 and 2 (used up to 4000 poses) have the same structure. Only the
  noise and which loop closures are kept differ, so their m varies by about 0.1 %.

## Figures

| file | content |
|---|---|
| [`approach1_datasets.png`](approach1_datasets.png) | ground truth at every target size; each row at one common scale, so the physical growth is visible |
| [`rotating_sphere.gif`](rotating_sphere.gif), [`rotating_torus.gif`](rotating_torus.gif), [`rotating_cube.gif`](rotating_cube.gif) | rotating 3-D views at about 4000 poses (dark = trajectory, blue = loop closures) |
| [`datasets_table.png`](datasets_table.png) | the table above, for slides |

Scripts: `step2_scale/plot_datasets.py --approach 1`, `step2_scale/animate_shapes.py`,
`step2_scale/table_datasets.py`.
