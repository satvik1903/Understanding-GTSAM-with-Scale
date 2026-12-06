"""
Step 2: reproduce Table I of Carlone et al., ICRA 2015 on one dataset.

For each starting guess, run Gauss-Newton (the paper's optimizer) and record
iterations, final cost and time. Levenberg-Marquardt is run as an extra comparison.

Cost = GTSAM's graph error, sum over factors of 0.5 * e^T Omega e. This is the metric
Table I uses: on the garage, our odometry cost (8,364) matches the paper's 8.36e3 exactly.

Usage (from the repo root):
    python convergence/src/table1.py            # sphere
    python convergence/src/table1.py torus
"""

import csv
import sys
import time
from pathlib import Path

import gtsam
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "shared"))
sys.path.insert(0, str(HERE))
from preprocess import load_dataset                                      # noqa: E402
from chordal import chordal_init                                         # noqa: E402
from plot_initial import positions, plot_3d, plot_3d_interactive         # noqa: E402

RESULTS = REPO / "results" / "step1_reproduce" / "our_chordal"
MAX_ITERS = 100


def optimize(ds, initial, method="GN", max_iters=MAX_ITERS):
    """Run GN, LM or Dogleg ("DL") from `initial`.
    Returns (result Values or None, iterations, seconds, error msg)."""
    params_cls, opt_cls = {
        "GN": (gtsam.GaussNewtonParams, gtsam.GaussNewtonOptimizer),
        "LM": (gtsam.LevenbergMarquardtParams, gtsam.LevenbergMarquardtOptimizer),
        "DL": (gtsam.DoglegParams, gtsam.DoglegOptimizer),
    }[method]
    params = params_cls()
    params.setMaxIterations(max_iters)     # stopping on small cost change: GTSAM defaults

    t = time.perf_counter()
    try:
        opt = opt_cls(ds.graph, initial, params)
        result = opt.optimize()
        return result, opt.iterations(), time.perf_counter() - t, ""
    except RuntimeError as exc:            # e.g. indeterminant linear system
        return None, -1, time.perf_counter() - t, str(exc).splitlines()[0][:80]


# (start, optimizer, max iterations)
MAIN_RUNS = [("odometry", "GN", MAX_ITERS), ("chordal (ours)", "GN", MAX_ITERS),
             ("odometry", "LM", MAX_ITERS), ("chordal (ours)", "LM", MAX_ITERS),
             ]   # Dogleg ("DL") dropped: it behaved like LM, only slower
FULL_RUNS = MAIN_RUNS + [("chordal (ours)", "GN", 1),          # paper reports 1 iteration
                         ("chordal+1GN (GTSAM)", "GN", MAX_ITERS)]  # GTSAM's own init


def run_table(ds, runs=MAIN_RUNS, verbose=True):
    """Run every (start, optimizer) in `runs` on dataset `ds`.
    Returns (rows: list of dicts, finals: {label: result Values})."""
    starts = {"odometry": (ds.initial, 0.0)}
    t = time.perf_counter()
    chordal = chordal_init(ds)
    starts["chordal (ours)"] = (chordal, time.perf_counter() - t)
    if any(s == "chordal+1GN (GTSAM)" for s, _, _ in runs):
        t = time.perf_counter()
        gtsam_init = gtsam.InitializePose3.initialize(ds.graph)
        starts["chordal+1GN (GTSAM)"] = (gtsam_init, time.perf_counter() - t)

    rows, finals = [], {}
    for start, method, iters in runs:
        init_vals, t_init = starts[start]
        result, n_it, t_opt, err = optimize(ds, init_vals, method, iters)
        cost0 = ds.graph.error(init_vals)
        cost = ds.graph.error(result) if result is not None else float("nan")
        label = f"{start} -> {method}" + (" (1 iter)" if iters == 1 else "")
        rows.append(dict(dataset=ds.name, n_poses=ds.n_poses, n_edges=ds.n_edges,
                         run=label, start=start, method=method,
                         start_cost=cost0, final_cost=cost, iterations=n_it,
                         init_time_s=t_init, opt_time_s=t_opt,
                         total_time_s=t_init + t_opt, error=err))
        if result is not None:
            finals[label] = result

    best = np.nanmin([r["final_cost"] for r in rows])
    for r in rows:
        r["cost_over_best"] = r["final_cost"] / best

    if verbose:
        print(f"\n{'run':<34}{'start cost':>15}{'final cost':>15}{'x best':>9}"
              f"{'iters':>7}{'init s':>8}{'opt s':>8}{'total s':>9}")
        for r in rows:
            print(f"{r['run']:<34}{r['start_cost']:>15.3e}{r['final_cost']:>15.3e}"
                  f"{r['cost_over_best']:>9.1f}{r['iterations']:>7}{r['init_time_s']:>8.2f}"
                  f"{r['opt_time_s']:>8.2f}{r['total_time_s']:>9.2f}  {r['error']}")
    return rows, finals


def main(name="sphere"):
    RESULTS.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(name)
    print(ds.summary())
    rows, finals = run_table(ds, FULL_RUNS)

    out_csv = RESULTS / f"table1_{name}.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nsaved: {out_csv}")

    # --- best solution, the accuracy reference for experiments/ (never overwrite) -------
    best_file = REPO / "step1_reproduce" / "results" / f"best_{name}.g2o"
    if not best_file.exists():
        best = min(finals, key=lambda k: ds.graph.error(finals[k]))
        between = gtsam.NonlinearFactorGraph()
        for k in range(ds.n_edges):                       # between factors, no prior
            between.add(ds.graph.at(k))
        gtsam.writeG2o(between, finals[best], str(best_file))
        print(f"saved: {best_file}  (from {best})")

    # --- plots: every optimizer, from odometry and from our chordal start --------
    plot_list = [(f"{start} -> {m}", f"{m.lower()}_from_{tag}")
                 for m in ("GN", "LM")
                 for start, tag in (("odometry", "odometry"), ("chordal (ours)", "chordal"))]
    for label, tag in plot_list:
        if label in finals:
            P = positions(finals[label], ds.n_poses)
            title = f"result of {label}"
            plot_3d(ds, P, RESULTS / f"{name}_{tag}.png", title)
            plot_3d_interactive(ds, P, RESULTS / f"{name}_{tag}.html", title)
            print(f"saved: {RESULTS / f'{name}_{tag}.png'} (+ .html)")


if __name__ == "__main__":
    main(*sys.argv[1:2])
