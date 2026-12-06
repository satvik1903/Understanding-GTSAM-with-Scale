"""
One Step 2 run, in its own process (so peak memory and timing are clean):
GTSAM chordal initialization (InitializePose3) + GTSAM optimizer, on either

  --mode synthetic : a synthetic graph from shared/synthetic.py (known ground truth), or
  --mode drop      : a benchmark dataset with a fraction of its loop closures removed
                     (accuracy measured against the full-graph solution from Step 1).

Prints one JSON line with sizes, times, peak memory, iterations, costs and accuracy.
Normally called by step2_scale/run_scaling.py.
"""
from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "shared"))
import gtsam  # noqa: E402
from preprocess import Dataset, load_dataset  # noqa: E402
from synthetic import make_synthetic  # noqa: E402

OPTIMIZERS = {
    "GN": (gtsam.GaussNewtonParams, gtsam.GaussNewtonOptimizer),
    "LM": (gtsam.LevenbergMarquardtParams, gtsam.LevenbergMarquardtOptimizer),
    "DL": (gtsam.DoglegParams, gtsam.DoglegOptimizer),
}


def peak_rss_mb() -> float:
    """Peak resident memory of this process so far, in MB (macOS: bytes, Linux: KB)."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if platform.system() == "Darwin" else r / 2**10


def drop_loop_closures(ds: Dataset, frac: float, seed: int) -> Dataset:
    """Copy of ds with a random `frac` of its loop closures removed (odometry and prior kept)."""
    rng = np.random.default_rng(seed)
    loop_idx = [k for k, (i, j) in enumerate(ds.edges) if abs(j - i) != 1]
    n_drop = int(round(frac * len(loop_idx)))
    drop = set(rng.choice(loop_idx, size=n_drop, replace=False).tolist()) if n_drop else set()
    graph = gtsam.NonlinearFactorGraph()
    edges = []
    for k in range(ds.graph.size()):
        f = ds.graph.at(k)
        if k < len(ds.edges):                 # between factors come first, in file order
            if k in drop:
                continue
            edges.append(ds.edges[k])
        graph.add(f)                          # the prior is the last factor
    return Dataset(name=f"{ds.name}-drop{int(round(100 * frac))}", dim=ds.dim, path=ds.path,
                   graph=graph, initial=ds.initial, n_poses=ds.n_poses, edges=edges,
                   has_prior=ds.has_prior)


def errors(est: gtsam.Values, ref: gtsam.Values, n: int) -> tuple[float, float]:
    """(position RMSE, mean rotation error in degrees). Pose 0 is pinned in both, no alignment."""
    p = np.array([est.atPose3(k).translation() - ref.atPose3(k).translation() for k in range(n)])
    rot = [np.linalg.norm(gtsam.Rot3.Logmap(est.atPose3(k).rotation().between(
        ref.atPose3(k).rotation()))) for k in range(n)]
    return float(np.sqrt(np.mean(np.sum(p ** 2, axis=1)))), float(np.degrees(np.mean(rot)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["synthetic", "drop"], required=True)
    ap.add_argument("--kind", choices=["sphere", "torus", "cube"], help="synthetic family")
    ap.add_argument("--n", type=int, help="synthetic target size")
    ap.add_argument("--dataset", help="benchmark dataset for --mode drop")
    ap.add_argument("--drop", type=float, default=0.0, help="fraction of loop closures removed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--opt", choices=list(OPTIMIZERS), default="GN")
    ap.add_argument("--max-iter", type=int, default=100)
    args = ap.parse_args()

    if args.mode == "synthetic":
        ds, ref = make_synthetic(args.kind, args.n, seed=args.seed)
        ref_name = "ground truth"
    else:
        full = load_dataset(args.dataset)
        ds = drop_loop_closures(full, args.drop, args.seed)
        ref_file = REPO / "step1_reproduce" / "results" / f"best_{args.dataset}.g2o"
        _, ref = gtsam.readG2o(str(ref_file), True)
        ref_name = "full-graph solution (Step 1)"
    mem_graph = peak_rss_mb()

    t0 = time.perf_counter()
    initial = gtsam.InitializePose3.initialize(ds.graph)
    t_init = time.perf_counter() - t0
    mem_init = peak_rss_mb()

    params_cls, opt_cls = OPTIMIZERS[args.opt]
    params = params_cls()
    params.setMaxIterations(args.max_iter)
    opt = opt_cls(ds.graph, initial, params)
    t0 = time.perf_counter()
    result = opt.optimize()
    t_opt = time.perf_counter() - t0
    mem_opt = peak_rss_mb()

    pos_err, rot_err = errors(result, ref, ds.n_poses)
    init_pos_err, init_rot_err = errors(initial, ref, ds.n_poses)   # chordal start, before GN
    print(json.dumps({
        "mode": args.mode, "kind": args.kind, "dataset": args.dataset or ds.name,
        "target_n": args.n, "drop_frac": args.drop, "seed": args.seed, "optimizer": args.opt,
        "n_poses": ds.n_poses, "n_edges": ds.n_edges, "n_loop_closures": ds.n_loop_closures,
        "t_init_s": t_init, "t_opt_s": t_opt, "t_total_s": t_init + t_opt,
        "iterations": opt.iterations(),
        "mem_graph_mb": mem_graph, "mem_peak_mb": mem_opt,
        "mem_init_extra_mb": mem_init - mem_graph, "mem_solve_extra_mb": mem_opt - mem_graph,
        "init_cost": ds.graph.error(initial), "final_cost": ds.graph.error(result),
        "pos_rmse": pos_err, "rot_err_deg": rot_err,
        "init_pos_rmse": init_pos_err, "init_rot_err_deg": init_rot_err,
        "accuracy_ref": ref_name,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
