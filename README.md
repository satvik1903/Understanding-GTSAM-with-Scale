# Understanding GTSAM with Scale

How do 3D pose-graph optimization problems behave in [GTSAM](https://gtsam.org) as they
get **larger and harder**? When do they optimize cleanly, when do they slow down, and
when do they break?

We study this on standard SLAM benchmark datasets from
[Luca Carlone's dataset page](https://lucacarlone.mit.edu/datasets/): sphere, torus, cube
grid and parking garage in 3D, plus Intel, MIT and Manhattan in 2D.

Team project for EECE 7150 (Autonomous Field Robotics), Northeastern University.

## Sub-questions

| Folder                 | Question                                                         |
|------------------------|------------------------------------------------------------------|
| `convergence/`         | How do measurement noise, the starting guess and outliers affect convergence? |
| `scaling/`             | How does solve time grow with problem size?                      |
| `incremental/`         | Incremental (iSAM2) vs batch optimization                        |
| `structure/`           | Does graph structure matter? 2D vs 3D                            |

Every sub-project loads data through the **shared preprocessor**, so all results are
computed on identical inputs with identical conventions.

## Quick start

```bash
git clone https://github.com/<owner>/Understanding-GTSAM-with-Scale.git
cd Understanding-GTSAM-with-Scale
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python shared/preprocess.py download   # fetch all 10 datasets into data/ (checksummed)
python shared/preprocess.py verify     # every line should say "ok"
python shared/preprocess.py info sphere
```

```python
import sys; sys.path.insert(0, "shared")
from preprocess import load_dataset
import gtsam

ds = load_dataset("sphere")              # factor graph + starting guess + prior on pose 0
result = gtsam.LevenbergMarquardtOptimizer(ds.graph, ds.initial).optimize()
print(ds.graph.error(ds.initial), "->", ds.graph.error(result))
```

See [`shared/README.md`](shared/README.md) for the full API and team conventions.

## Repository layout

```
├── shared/          team preprocessor: download, checksum, load, subset, export
├── data/            datasets are downloaded here (not committed; see data/SOURCES.md)
├── convergence/     noise / starting guess / outliers
└── requirements.txt
```

## Data

The `.g2o` files are **not** stored in this repo. `shared/preprocess.py download` fetches
them from the original links and checks their SHA-256 checksums against
`shared/datasets.json`. Sources and citation: [`data/SOURCES.md`](data/SOURCES.md).
