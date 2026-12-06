"""
Benchmark the EXISTING pipeline on one synthetic instance, in its own process:

    graph construction  ->  chordal initialization  ->  Gauss-Newton (GTSAM defaults)

GTSAM defaults: linear solver MULTIFRONTAL_CHOLESKY, ordering COLAMD, max 100 iterations,
relative / absolute error tolerance 1e-5.

Each phase is timed separately; memory is observed at every phase boundary (current resident
memory and the process peak so far). The chordal initialization is run (and timed) again as
part of the pipeline and checked against the saved start from run_init.py; the optimizer then
starts from the SAVED poses, so every method compared later starts identically.

Every Gauss-Newton iteration is recorded through GTSAM's iterationHook (time, objective), and
the termination reason is decided with GTSAM's own checkConvergence rule.

Writes step2_scale/old_results/bench_gn/histories/<kind>_n<target>_s<seed>.json and prints one JSON
line. Normally called by step2_scale/run_bench.py.
"""
from __future__ import annotations

import argparse
import json
import math
import resource
import platform
import sys
import time
from pathlib import Path

T_START = time.perf_counter()

import gtsam  # noqa: E402
import numpy as np  # noqa: E402
import psutil  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "shared"))
sys.path.insert(0, str(REPO / "step2_scale"))
from init_one import init_path, load_init  # noqa: E402
from synthetic import make_synthetic  # noqa: E402

OUT = REPO / "step2_scale" / "old_results" / "bench_gn"
_PROC = psutil.Process()


def mem() -> dict:
    """Current resident memory and process peak so far, in MB."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak = peak / 2**20 if platform.system() == "Darwin" else peak / 2**10
    return {"rss_mb": _PROC.memory_info().rss / 2**20, "peak_mb": peak}


def degree_stats(n: int, edges) -> dict:
    e = np.asarray(edges)
    deg = np.bincount(e.ravel(), minlength=n)
    return {"deg_min": int(deg.min()), "deg_mean": float(deg.mean()),
            "deg_median": float(np.median(deg)), "deg_max": int(deg.max()),
            "deg_std": float(deg.std())}


def termination(hist, params, init_error: float, iterations: int) -> str:
    """Why GTSAM's defaultOptimize stopped (same rule: checkConvergence + max iterations)."""
    rel, abs_, err_tol = (params.getRelativeErrorTol(), params.getAbsoluteErrorTol(),
                          params.getErrorTol())
    if not hist:
        return "no iteration (start already below errorTol)" if init_error <= err_tol \
            else "no iteration"
    _, e0, e1 = hist[-1][:3]
    if not math.isfinite(e1):
        return "numerical failure: non-finite objective"
    if e1 > e0:
        return "stopped: objective increased"
    if e1 <= err_tol:
        return f"converged: objective <= errorTol ({err_tol:g})"
    if e0 - e1 <= abs_:
        return f"converged: absolute decrease <= {abs_:g}"
    if (e0 - e1) / e0 <= rel:
        return f"converged: relative decrease <= {rel:g}"
    if iterations >= params.getMaxIterations():
        return f"max iterations ({params.getMaxIterations()})"
    return "stopped (other)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["sphere", "torus", "cube"], required=True)
    ap.add_argument("--n", type=int, required=True, help="target number of poses")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-iter", type=int, default=100)
    args = ap.parse_args()
    phases = {"start": mem()}

    # 1) graph construction (generate trajectory + noisy measurements + factor graph)
    t0 = time.perf_counter()
    ds, truth = make_synthetic(args.kind, args.n, seed=args.seed)
    t_build = time.perf_counter() - t0
    phases["after_construction"] = mem()

    # 2) chordal initialization (existing initializer), timed
    t0 = time.perf_counter()
    chordal = gtsam.InitializePose3.initialize(ds.graph)
    t_init = time.perf_counter() - t0
    phases["after_initialization"] = mem()
    saved = init_path(args.kind, args.n, args.seed)
    if saved.exists():
        initial = load_init(saved)
        init_match = max(float(np.abs(initial.atPose3(k).matrix() - chordal.atPose3(k).matrix()).max())
                         for k in range(ds.n_poses))
    else:
        initial, init_match = chordal, float("nan")

    # 3) Gauss-Newton, GTSAM defaults, every iteration recorded
    params = gtsam.GaussNewtonParams()
    params.setMaxIterations(args.max_iter)
    hist = []
    t_opt0 = [0.0]
    params.iterationHook = lambda it, e0, e1: hist.append(
        (int(it), float(e0), float(e1), time.perf_counter() - t_opt0[0]))
    n_factors = ds.graph.size()
    init_error = ds.graph.error(initial)
    failure = ""
    t0 = time.perf_counter()
    t_opt0[0] = t0
    try:
        opt = gtsam.GaussNewtonOptimizer(ds.graph, initial, params)
        result = opt.optimize()
        iterations = opt.iterations()
        final_error = ds.graph.error(result)
    except RuntimeError as e:                          # e.g. indeterminant linear system
        failure, iterations, final_error, result = f"numerical failure: {e}", len(hist), \
            float("nan"), None
    t_opt = time.perf_counter() - t0
    phases["after_optimization"] = mem()
    reason = failure or termination(hist, params, init_error, iterations)

    if result is not None:
        p = np.array([result.atPose3(k).translation() - truth.atPose3(k).translation()
                      for k in range(ds.n_poses)])
        pos_rmse = float(np.sqrt(np.mean(np.sum(p ** 2, axis=1))))
    else:
        pos_rmse = float("nan")

    history = [{"iteration": 0, "time_s": 0.0, "objective": init_error}] + \
        [{"iteration": it, "time_s": t, "objective": e1} for it, _, e1, t in hist]
    OUT.joinpath("histories").mkdir(parents=True, exist_ok=True)
    hpath = OUT / "histories" / f"{args.kind}_n{args.n}_s{args.seed}.json"
    hpath.write_text(json.dumps({"kind": args.kind, "target_n": args.n, "n_poses": ds.n_poses,
                                 "n_factors": n_factors, "history": history}))

    row = {
        "kind": args.kind, "target_n": args.n, "seed": args.seed,
        "n_poses": ds.n_poses, "n_edges": ds.n_edges, "n_loop_closures": ds.n_loop_closures,
        "n_factors": n_factors, **degree_stats(ds.n_poses, ds.edges),
        "optimizer": "GaussNewton", "linear_solver": params.getLinearSolverType(),
        "ordering": params.getOrderingType(), "max_iterations": args.max_iter,
        "t_construction_s": t_build, "t_init_s": t_init, "t_opt_s": t_opt,
        "t_total_s": t_build + t_init + t_opt,
        "t_process_s": time.perf_counter() - T_START,
        "iterations": iterations, "t_per_iteration_s": t_opt / iterations if iterations else
        float("nan"),
        "init_objective": init_error, "final_objective": final_error,
        "init_objective_per_residual": init_error / n_factors,
        "final_objective_per_residual": final_error / n_factors,
        "expected_optimum_per_residual": 3 * (ds.n_edges - ds.n_poses + 1) / n_factors,
        "termination": reason, "pos_rmse_vs_truth": pos_rmse,
        "saved_init_max_abs_diff": init_match,
        "history_file": str(hpath.relative_to(REPO)),
    }
    for phase, m in phases.items():
        row[f"rss_{phase}_mb"] = m["rss_mb"]
        row[f"peak_{phase}_mb"] = m["peak_mb"]
    row["peak_process_mb"] = phases["after_optimization"]["peak_mb"]
    print(json.dumps(row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
