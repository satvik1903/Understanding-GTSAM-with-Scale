"""
Chordal initialization for ONE synthetic instance, in its own process (clean time and memory).

Runs the existing GTSAM chordal initializer, gtsam.InitializePose3.initialize(graph), once,
records its runtime, memory and objective, and saves the initialized poses so that every
optimizer compared later starts from exactly the same values (load them with load_init()).

Objective per residual = GTSAM error 0.5 * sum ||whitened residual||^2 divided by the number
of factors (m between factors + 1 prior). For a correct solution it is about 3 (6-dof
residuals), so it can be compared across sizes. Reported for the chordal start, and for
reference at the odometry guess and at the ground truth.

Normally called by step2_scale/run_init.py. Prints one JSON line.
    python step2_scale/init_one.py --kind torus --n 4000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import gtsam
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "shared"))
sys.path.insert(0, str(REPO / "step2_scale"))
from run_one import errors, peak_rss_mb  # noqa: E402
from synthetic import make_synthetic  # noqa: E402

INIT_DIR = REPO / "results" / "2_chordal_init" / "starts"


def init_path(kind: str, target_n: int, seed: int = 0) -> Path:
    return INIT_DIR / f"{kind}_n{target_n}_s{seed}_chordal.npz"


def save_init(path: Path, values: gtsam.Values, n: int, **meta) -> None:
    """Lossless: the 4x4 matrix of every pose, float64, keys 0..n-1."""
    path.parent.mkdir(parents=True, exist_ok=True)
    poses = np.stack([values.atPose3(k).matrix() for k in range(n)])
    np.savez_compressed(path, poses=poses, **{k: np.asarray(v) for k, v in meta.items()})


def load_init(path: Path) -> gtsam.Values:
    """The saved chordal initialization as gtsam.Values (identical start for every optimizer)."""
    values = gtsam.Values()
    for k, T in enumerate(np.load(path)["poses"]):
        values.insert(k, gtsam.Pose3(T))
    return values


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["sphere", "torus", "cube"], required=True)
    ap.add_argument("--n", type=int, required=True, help="target number of poses")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ds, truth = make_synthetic(args.kind, args.n, seed=args.seed)
    mem_graph = peak_rss_mb()

    t0 = time.perf_counter()
    initial = gtsam.InitializePose3.initialize(ds.graph)
    t_init = time.perf_counter() - t0
    mem_init = peak_rss_mb()

    n_factors = ds.graph.size()
    init_cost = ds.graph.error(initial)
    pos_err, rot_err = errors(initial, truth, ds.n_poses)
    out = init_path(args.kind, args.n, args.seed)
    save_init(out, initial, ds.n_poses, kind=args.kind, target_n=args.n, seed=args.seed,
              t_init_s=t_init)
    # sanity: the saved file reproduces the start exactly
    assert abs(ds.graph.error(load_init(out)) - init_cost) <= 1e-9 * max(1.0, init_cost)

    print(json.dumps({
        "kind": args.kind, "target_n": args.n, "seed": args.seed,
        "n_poses": ds.n_poses, "n_edges": ds.n_edges, "n_loop_closures": ds.n_loop_closures,
        "n_factors": n_factors,
        "t_init_s": t_init,
        "mem_graph_mb": mem_graph, "mem_peak_mb": mem_init, "mem_init_extra_mb": mem_init - mem_graph,
        "init_cost": init_cost, "init_cost_per_residual": init_cost / n_factors,
        "odom_cost_per_residual": ds.graph.error(ds.initial) / n_factors,
        "truth_cost_per_residual": ds.graph.error(truth) / n_factors,
        "init_pos_rmse": pos_err, "init_rot_err_deg": rot_err,
        "init_file": str(out.relative_to(REPO)),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
