# Shared preprocessor (AFR Project 1, whole team)

**Purpose:** all four sub-projects must use the **same data, loaded the same way**.
Load every dataset through `preprocess.py`. Don't write your own `.g2o` loader, and don't
use files from anywhere else.

## Setup (once)

Requirements: Python 3.10+, `gtsam` (we use 4.3.0), `numpy`.

```bash
cd Understanding-GTSAM-with-Scale
pip install -r requirements.txt        # gtsam, numpy, matplotlib
python shared/preprocess.py download   # downloads all 10 datasets into data/
python shared/preprocess.py verify     # every line must say "ok"
```

`download` checks each file's **SHA-256 checksum** against `datasets.json`. If Dropbox
ever serves a different file, it refuses and tells you. In that case, ask the team
before using a different file.

To keep the data somewhere else, set `AFR_DATA_DIR=/path/to/folder` or pass
`--data-dir /path`.

## Datasets

| name     | dim | poses | edges  | loop closures | notes                     |
|----------|-----|------:|-------:|--------------:|---------------------------|
| `sphere` | 3D  | 2200  | 8647   | 6448          | synthetic, big noise      |
| `torus`  | 3D  | 5000  | 9048   | 4049          | synthetic                 |
| `grid`   | 3D  | 8000  | 22236  | 14237         | synthetic cube, dense     |
| `garage` | 3D  | 1661  | 6275   | 4615          | real data                 |
| `intel`  | 2D  | 1228  | 1483   | 256           | real data                 |
| `mitb`   | 2D  | 808   | 827    | 20            | real data                 |
| `m3500`  | 2D  | 3500  | 5453   | 1954          | synthetic Manhattan world |
| `m3500a/b/c` | 2D | 3500 | 5453 | 1954          | M3500 with more rotation noise |

`python preprocess.py list` prints this from the registry.

## Use from Python

```python
import sys; sys.path.insert(0, "path/to/Understanding-GTSAM-with-Scale/shared")
from preprocess import load_dataset
import gtsam

ds = load_dataset("sphere")                 # full graph + prior on pose 0
print(ds.summary())

result = gtsam.LevenbergMarquardtOptimizer(ds.graph, ds.initial).optimize()
print(ds.graph.error(ds.initial), "->", ds.graph.error(result))

small = load_dataset("sphere", n_poses=500) # first 500 poses only
```

`load_dataset(name, n_poses=None, add_prior=True)` returns a `Dataset` with:

| field          | meaning                                                              |
|----------------|----------------------------------------------------------------------|
| `graph`        | `gtsam.NonlinearFactorGraph`: between factors (+ prior if requested) |
| `initial`      | `gtsam.Values`: starting guess = the file's vertices (odometry chain) |
| `dim`          | 2 or 3 (`Pose2` or `Pose3`)                                         |
| `n_poses`, `n_edges`, `n_odometry`, `n_loop_closures` | counts                        |
| `edges`        | list of `(i, j)` in **file order**, prior excluded                   |

## Command line

```bash
python preprocess.py info sphere                    # summary of the full dataset
python preprocess.py info sphere --n 500            # summary of the first 500 poses
python preprocess.py export sphere --n 500 --out sphere_500.g2o   # subset as .g2o
```

## Team conventions (fixed in `preprocess.py`)

1. **Keys:** the GTSAM key of a pose = its id in the file (0..N-1).
2. **First N poses:** poses `0..N-1` plus every edge whose **both** ends are `< N`.
3. **Odometry vs loop closure:** edge `(i, j)` is odometry if `|j - i| == 1`.
4. **Prior:** one prior on pose 0, at its initial value, σ = `1e-3` on every axis.
   It removes the gauge freedom (otherwise the whole graph could slide and rotate).
5. **Edge order:** file order is kept. This is relevant for incremental/iSAM2 work.
6. **Noise models:** taken from the file's information matrices via `gtsam.readG2o`.
   That function also reorders g2o's [translation, rotation] into GTSAM's
   [rotation, translation].
7. **Starting guess:** the file's vertices. To use another one (e.g. chordal), build it
   from `ds.graph`, and say so in your results.

If you need a convention changed, change it in this file for everyone. Don't change it
in your own copy.
