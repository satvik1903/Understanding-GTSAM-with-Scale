"""
One run = one graph x one starting guess x one optimizer, in its own process
(clean timing; a crash or a hang only loses that run). Prints one JSON line.

Used by the drivers in experiments/ (Steps 2-4 extensions):
  graph   : synthetic (--kind, --n, --seed, --sigma-r)  or  real file (--dataset)
            optionally with a fraction of loop closures removed (--drop, --pattern)
  start   : odometry | chordal | truth   (chordal = team implementation, shared/initialization.py;
            truth = start at the ground truth, gives the reference minimum)
  opt     : GN | LM | DL

Accuracy: synthetic graphs are compared with the ground truth; real files with
step1_reproduce/results/best_<dataset>.g2o (the best full-graph solution from Step 1).
Pose 0 is pinned by the prior in every run, so no alignment is needed.

Example:
  python experiments/worker.py --kind torus --n 2000 --start odometry --opt LM
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "shared"))
import gtsam  # noqa: E402
from initialization import chordal  # noqa: E402
from preprocess import Dataset, load_dataset  # noqa: E402
from synthetic import make_synthetic  # noqa: E402

OPTIMIZERS = {
    "GN": (gtsam.GaussNewtonParams, gtsam.GaussNewtonOptimizer),
    "LM": (gtsam.LevenbergMarquardtParams, gtsam.LevenbergMarquardtOptimizer),
    "DL": (gtsam.DoglegParams, gtsam.DoglegOptimizer),
}


def peak_mb() -> float:
    """Peak resident memory of this process so far [MB] (Linux reports KB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def drop_loops(ds: Dataset, frac: float, seed: int, pattern: str = "random") -> Dataset:
    """Copy of ds without a fraction `frac` of its loop closures. Odometry + prior kept.

    pattern: random   - any loop closures, uniformly at random
             long     - the loop closures with the LARGEST time gap |j - i| first
             short    - the loop closures with the SMALLEST time gap first
             late     - the loop closures closed LAST in time (largest j) first
    """
    loops = [k for k, (i, j) in enumerate(ds.edges) if abs(j - i) != 1]
    n_drop = int(round(frac * len(loops)))
    if pattern == "random":
        rng = np.random.default_rng(seed)
        order = rng.permutation(loops).tolist()
    else:
        key = {"long": lambda k: -abs(ds.edges[k][1] - ds.edges[k][0]),
               "short": lambda k: abs(ds.edges[k][1] - ds.edges[k][0]),
               "late": lambda k: -max(ds.edges[k])}[pattern]
        rng = np.random.default_rng(seed)               # random tie-breaking
        order = sorted(rng.permutation(loops).tolist(), key=key)
    drop = set(order[:n_drop])
    graph, edges = gtsam.NonlinearFactorGraph(), []
    for k in range(ds.graph.size()):
        if k < len(ds.edges):                           # between factors first, prior last
            if k in drop:
                continue
            edges.append(ds.edges[k])
        graph.add(ds.graph.at(k))
    return Dataset(name=f"{ds.name}-{pattern}{int(round(100 * frac))}", dim=ds.dim,
                   path=ds.path, graph=graph, initial=ds.initial, n_poses=ds.n_poses,
                   edges=edges, has_prior=ds.has_prior)


def errors(est: gtsam.Values, ref: gtsam.Values, n: int) -> tuple[float, float]:
    """(position RMSE, mean rotation error in degrees)."""
    p = np.array([est.atPose3(k).translation() - ref.atPose3(k).translation() for k in range(n)])
    rot = [np.linalg.norm(gtsam.Rot3.Logmap(est.atPose3(k).rotation().between(
        ref.atPose3(k).rotation()))) for k in range(n)]
    return float(np.sqrt(np.mean(np.sum(p ** 2, axis=1)))), float(np.degrees(np.mean(rot)))


def build(args) -> tuple[Dataset, gtsam.Values, str]:
    if args.dataset:
        ds = load_dataset(args.dataset)
        _, ref = gtsam.readG2o(str(REPO / "step1_reproduce" / "results"
                                   / f"best_{args.dataset}.g2o"), True)
        ref_name = "best full-graph solution"
    else:
        ds, ref = make_synthetic(args.kind, args.n, seed=args.seed, sigma_r=args.sigma_r)
        ref_name = "ground truth"
    if args.drop > 0:
        ds = drop_loops(ds, args.drop, args.seed, args.pattern)
    return ds, ref, ref_name


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["sphere", "torus", "cube"])
    ap.add_argument("--n", type=int)
    ap.add_argument("--dataset", help="real file instead of a synthetic graph")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sigma-r", type=float, default=None, help="rotation noise [rad]")
    ap.add_argument("--drop", type=float, default=0.0, help="fraction of loop closures removed")
    ap.add_argument("--pattern", default="random", choices=["random", "long", "short", "late"])
    ap.add_argument("--start", choices=["odometry", "chordal", "truth"], required=True)
    ap.add_argument("--opt", choices=list(OPTIMIZERS), required=True)
    ap.add_argument("--max-iter", type=int, default=100)
    ap.add_argument("--save", type=Path, default=None,
                    help="write start + final positions (n x 3) to this .npz")
    args = ap.parse_args()

    ds, ref, ref_name = build(args)
    mem_graph = peak_mb()                          # python + gtsam + the graph itself

    t0 = time.perf_counter()
    if args.start == "odometry":
        initial = ds.initial
    elif args.start == "chordal":
        initial = chordal(ds)
    else:                      # reference run: start AT the truth / best solution
        initial = ref
    t_init = time.perf_counter() - t0
    mem_init = peak_mb()

    params_cls, opt_cls = OPTIMIZERS[args.opt]
    params = params_cls()
    params.setMaxIterations(args.max_iter)
    status, iters = "ok", -1
    t0 = time.perf_counter()
    try:
        opt = opt_cls(ds.graph, initial, params)
        result = opt.optimize()
        iters = opt.iterations()
    except RuntimeError as exc:                        # e.g. indeterminant linear system
        result, status = initial, "error: " + str(exc).splitlines()[0][:60]
    t_opt = time.perf_counter() - t0
    mem_peak = peak_mb()

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        P = lambda v: np.array([v.atPose3(k).translation() for k in range(ds.n_poses)])
        np.savez_compressed(args.save, start=P(initial).astype(np.float32),
                            final=P(result).astype(np.float32), truth=P(ref).astype(np.float32))
    pos, rot = errors(result, ref, ds.n_poses)
    pos0, rot0 = errors(initial, ref, ds.n_poses)
    print(json.dumps({
        "kind": args.kind or args.dataset, "n_target": args.n, "seed": args.seed,
        "sigma_r": args.sigma_r, "drop": args.drop, "pattern": args.pattern,
        "start": args.start, "opt": args.opt,
        "n_poses": ds.n_poses, "n_edges": ds.n_edges, "n_loops": ds.n_loop_closures,
        "t_init_s": t_init, "t_opt_s": t_opt, "t_total_s": t_init + t_opt,
        "iterations": iters, "status": status,
        "mem_graph_mb": mem_graph, "mem_peak_mb": mem_peak,
        "mem_init_extra_mb": mem_init - mem_graph, "mem_solve_extra_mb": mem_peak - mem_init,
        "init_cost": ds.graph.error(initial), "final_cost": ds.graph.error(result),
        "init_pos_rmse": pos0, "init_rot_err_deg": rot0,
        "pos_rmse": pos, "rot_err_deg": rot, "accuracy_ref": ref_name,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
