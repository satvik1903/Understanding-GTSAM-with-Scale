"""
Baseline: run GTSAM on the 3D benchmark datasets (sphere-a, torus, cube) the way
Carlone et al., ICRA 2015 ("Initialization Techniques for 3D SLAM", Table I) did,
plus LM and Dogleg.

For every dataset x starting guess x optimizer it records:
  initial / final cost (graph.error, GTSAM's 0.5 * sum of whitened squared residuals),
  iterations, init time, optimize time, cost after every iteration,
  and how far the final trajectory is from the best solution found for that dataset.

Starting guesses
  odometry : the file's vertices (shared preprocessor default)
  chordal  : gtsam.InitializePose3.initialize -- the paper authors' own implementation,
             released in GTSAM (chordal relaxation for rotations, then a Gauss-Newton
             refinement to recover translations)

Optimizers: Gauss-Newton (GN, what the paper used), Levenberg-Marquardt (LM), Dogleg (DL).
All use GTSAM default parameters except maxIterations (--max-iter).

"Correct" vs "stuck": there is no ground truth. For each dataset the lowest final cost
over all runs is taken as the best solution. A run counts as correct if its final cost is
within 1% of the best and its positions are within --pos-tol (RMSE) of the best. Pose 0 is
pinned by the prior in every run, so no alignment is needed.

Usage (from the repo root):
  python step1_reproduce/run_baseline.py                      # sphere, torus, grid
  python step1_reproduce/run_baseline.py --datasets sphere --repeats 3
Outputs go to step1_reproduce/results/.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "shared"))
from preprocess import load_dataset  # noqa: E402

import gtsam  # noqa: E402

PAPER_NAMES = {"sphere": "sphere-a", "torus": "torus", "grid": "cube"}

OPTIMIZERS = {
    "GN": (gtsam.GaussNewtonParams, gtsam.GaussNewtonOptimizer),
    "LM": (gtsam.LevenbergMarquardtParams, gtsam.LevenbergMarquardtOptimizer),
    "DL": (gtsam.DoglegParams, gtsam.DoglegOptimizer),
}

FIELDS = ["dataset", "paper_name", "n_poses", "n_edges", "n_loop_closures",
          "init", "optimizer", "t_init_s", "t_opt_s", "iterations",
          "initial_error", "final_error", "pos_rmse_to_best", "rot_err_deg_to_best",
          "correct", "status"]


def make_initial(ds, how: str) -> tuple[gtsam.Values, float]:
    if how == "odometry":
        return ds.initial, 0.0
    if how == "chordal":
        t0 = time.perf_counter()
        values = gtsam.InitializePose3.initialize(ds.graph)
        return values, time.perf_counter() - t0
    raise ValueError(how)


def optimize(graph, initial, opt_name: str, max_iter: int, repeats: int):
    """Returns (median time, iterations, result, cost history [cost after iter 0..k])."""
    params_cls, opt_cls = OPTIMIZERS[opt_name]
    times, history = [], []
    result, iters = None, 0
    for rep in range(repeats):
        params = params_cls()
        params.setMaxIterations(max_iter)
        hist = [graph.error(initial)]
        params.iterationHook = lambda it, e_before, e_after: hist.append(e_after)
        opt = opt_cls(graph, initial, params)
        t0 = time.perf_counter()
        result = opt.optimize()
        times.append(time.perf_counter() - t0)
        iters, history = opt.iterations(), hist
    return statistics.median(times), iters, result, history


def positions(values: gtsam.Values, n: int) -> np.ndarray:
    return np.array([values.atPose3(k).translation() for k in range(n)])


def rot_err_deg(a: gtsam.Values, b: gtsam.Values, n: int) -> float:
    errs = [np.linalg.norm(gtsam.Rot3.Logmap(a.atPose3(k).rotation().between(b.atPose3(k).rotation())))
            for k in range(n)]
    return float(np.degrees(np.mean(errs)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["sphere", "torus", "grid"])
    ap.add_argument("--inits", nargs="+", default=["odometry", "chordal"],
                    choices=["odometry", "chordal"])
    ap.add_argument("--optimizers", nargs="+", default=["GN", "LM", "DL"], choices=list(OPTIMIZERS))
    ap.add_argument("--max-iter", type=int, default=100)
    ap.add_argument("--repeats", type=int, default=1, help="timed runs (median)")
    ap.add_argument("--pos-tol", type=float, default=0.1, help="position RMSE to count as correct")
    ap.add_argument("--out", type=Path, default=REPO / "step1_reproduce" / "results")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows, histories = [], {}
    for name in args.datasets:
        ds = load_dataset(name)
        n = ds.n_poses
        print(f"\n== {ds.summary()}")
        runs = []          # (row, result values)
        inits = {}
        for init_name in args.inits:
            initial, t_init = make_initial(ds, init_name)
            inits[init_name] = initial
            print(f"  {init_name:8s} init: cost {ds.graph.error(initial):.4g}  ({t_init:.2f} s)")
            for opt_name in args.optimizers:
                row = {"dataset": name, "paper_name": PAPER_NAMES.get(name, name),
                       "n_poses": n, "n_edges": ds.n_edges,
                       "n_loop_closures": ds.n_loop_closures,
                       "init": init_name, "optimizer": opt_name, "t_init_s": t_init,
                       "initial_error": ds.graph.error(initial)}
                try:
                    t_opt, iters, result, hist = optimize(ds.graph, initial, opt_name,
                                                          args.max_iter, args.repeats)
                    row.update(t_opt_s=t_opt, iterations=iters,
                               final_error=ds.graph.error(result), status="ok")
                    if row["final_error"] > row["initial_error"]:
                        row["status"] = "cost increased"
                    elif iters == 0:
                        row["status"] = "no progress (0 iterations)"
                    elif iters >= args.max_iter:
                        row["status"] = "hit max iterations"
                except RuntimeError as e:     # e.g. IndeterminateLinearSystemException
                    result, hist = None, []
                    row.update(t_opt_s=float("nan"), iterations=0,
                               final_error=float("nan"),
                               status=f"error: {str(e).strip().splitlines()[0]}")
                histories[f"{name}/{init_name}/{opt_name}"] = hist
                runs.append((row, result))
                print(f"    {opt_name}: cost {row['final_error']:.4g}  "
                      f"{row['iterations']:3d} it  {row['t_opt_s']:.2f} s  [{row['status']}]",
                      flush=True)

        # compare every run to the best one for this dataset
        ok_runs = [(r, v) for r, v in runs if v is not None]
        best_row, best_vals = min(ok_runs, key=lambda rv: rv[0]["final_error"])
        best_pos = positions(best_vals, n)
        for row, vals in runs:
            if vals is None:
                row.update(pos_rmse_to_best=float("nan"), rot_err_deg_to_best=float("nan"),
                           correct=False)
                continue
            rmse = float(np.sqrt(np.mean(np.sum((positions(vals, n) - best_pos) ** 2, axis=1))))
            row["pos_rmse_to_best"] = rmse
            row["rot_err_deg_to_best"] = rot_err_deg(vals, best_vals, n)
            row["correct"] = bool(row["final_error"] <= 1.01 * best_row["final_error"]
                                  and rmse <= args.pos_tol)
        rows += [r for r, _ in runs]

        # save trajectories for plotting: inits + every final result
        traj = {f"init/{k}": positions(v, n) for k, v in inits.items()}
        traj |= {f"final/{r['init']}/{r['optimizer']}": positions(v, n)
                 for r, v in runs if v is not None}
        np.savez_compressed(args.out / f"traj_{name}.npz", **traj)

        # best solution as a reference .g2o (for the convergence sub-project)
        no_prior = load_dataset(name, add_prior=False)
        gtsam.writeG2o(no_prior.graph, best_vals, str(args.out / f"best_{name}.g2o"))

    with (args.out / "baseline.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    (args.out / "histories.json").write_text(json.dumps(histories))

    # markdown table, same layout idea as the paper's Table I
    lines = ["| dataset | init | opt | iters | initial cost | final cost | time (s) | pos RMSE to best | correct |",
             "|---|---|---|--:|--:|--:|--:|--:|:-:|"]
    for r in rows:
        t = r["t_init_s"] + r["t_opt_s"]
        lines.append(f"| {r['paper_name']} | {r['init']} | {r['optimizer']} | {r['iterations']} | "
                     f"{r['initial_error']:.3g} | {r['final_error']:.3g} | {t:.2f} | "
                     f"{r['pos_rmse_to_best']:.3g} | {'yes' if r['correct'] else '**no**'} |")
    (args.out / "baseline.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nwrote {args.out}/baseline.csv, baseline.md, histories.json, traj_*.npz, best_*.g2o")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
