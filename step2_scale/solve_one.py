"""
One solver run on one synthetic instance, in its own process (Step 2, solver comparison).

    graph construction -> load the SAVED chordal start -> nonlinear optimizer with a chosen
    linear solver

Nonlinear optimizer : GN (Gauss-Newton) or LM (Levenberg-Marquardt), GTSAM implementations.
Linear solver       : direct = sparse multifrontal Cholesky (GTSAM default) with an ordering
                      (COLAMD default, METIS available), or
                      pcg    = GTSAM's iterative PCG (linear solver type ITERATIVE) with a
                      block-Jacobi (default) or no ("dummy") preconditioner.
The objective (the factor graph) and the initial estimate (the saved chordal start, see
init_one.py) are identical for every configuration.

Recorded: construction time, optimization time, memory at phase boundaries and peak,
nonlinear iterations, INNER PCG iterations (per linear solve, parsed from GTSAM's PCG
summary lines, kept separate from nonlinear iterations), objective after every nonlinear
iteration with its elapsed time, and GTSAM's termination reason. Whether a run actually
converged is decided later against a shared accuracy target (analyze_solvers.py), not here.

The per-iteration log (logs/<run_id>.log) is written while the run is going, so a run killed
by the watchdog still leaves its history behind. Prints one JSON line.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import gtsam
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "shared"))
sys.path.insert(0, str(REPO / "step2_scale"))
from bench_one import degree_stats, mem, termination  # noqa: E402
from init_one import init_path, load_init  # noqa: E402
from synthetic import make_synthetic  # noqa: E402

OUT = REPO / "results" / "step2_scale" / "solvers"


def config_name(a) -> str:
    name = f"{a.nonlinear}-{a.linear}"
    if a.linear == "pcg" and a.precond != "blockjacobi":
        name += f"-{a.precond}"
    if a.linear == "direct" and a.ordering != "COLAMD":
        name += f"-{a.ordering}"
    return name


def make_params(a):
    params = gtsam.LevenbergMarquardtParams() if a.nonlinear == "LM" else gtsam.GaussNewtonParams()
    params.setMaxIterations(a.max_iter)
    params.setRelativeErrorTol(a.rel_tol)
    params.setAbsoluteErrorTol(a.abs_tol)
    if a.linear == "direct":
        params.setLinearSolverType("MULTIFRONTAL_CHOLESKY")
        params.setOrderingType(a.ordering)
    else:
        pcg = gtsam.PCGSolverParameters()
        pcg.setVerbosity("COMPLEXITY")         # one summary line per linear solve
        pcg.preconditioner = (gtsam.BlockJacobiPreconditionerParameters()
                              if a.precond == "blockjacobi"
                              else gtsam.DummyPreconditionerParameters())
        pcg.maxIterations = a.pcg_max_iter
        pcg.epsilon_rel = a.pcg_eps_rel
        pcg.epsilon_abs = a.pcg_eps_abs
        params.setLinearSolverType("ITERATIVE")
        params.setIterativeParams(pcg)
    return params


ITER_RE = re.compile(r"^\[ITER\] (\d+) (\S+) (\S+) (\S+)$")
PCG_RE = re.compile(r"^\[PCG\] iterations = (\d+)")


def parse_log(text: str):
    """-> history [(iteration, objective_after, t)], inner PCG iterations per nonlinear iteration."""
    hist, inner, pending = [], [], []
    for line in text.splitlines():
        m = ITER_RE.match(line)
        if m:
            hist.append((int(m.group(1)), float(m.group(2)), float(m.group(3)),
                         float(m.group(4))))
            inner.append(pending)
            pending = []
            continue
        m = PCG_RE.match(line)
        if m:
            pending.append(int(m.group(1)))
    return hist, inner, pending          # pending = solves after the last accepted iteration


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["sphere", "torus", "cube"], required=True)
    ap.add_argument("--n", type=int, required=True, help="target number of poses")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeat", type=int, default=0, help="repetition index (label only)")
    ap.add_argument("--nonlinear", choices=["GN", "LM"], default="GN")
    ap.add_argument("--linear", choices=["direct", "pcg"], default="direct")
    ap.add_argument("--ordering", choices=["COLAMD", "METIS"], default="COLAMD")
    ap.add_argument("--precond", choices=["blockjacobi", "dummy"], default="blockjacobi")
    ap.add_argument("--max-iter", type=int, default=100)
    ap.add_argument("--rel-tol", type=float, default=1e-5)
    ap.add_argument("--abs-tol", type=float, default=1e-5)
    ap.add_argument("--pcg-max-iter", type=int, default=500)
    ap.add_argument("--pcg-eps-rel", type=float, default=1e-3)
    ap.add_argument("--pcg-eps-abs", type=float, default=1e-3)
    a = ap.parse_args()
    cfg = config_name(a)
    run_id = f"{a.kind}_n{a.n}_s{a.seed}_{cfg}_r{a.repeat}"
    phases = {"start": mem()}

    t0 = time.perf_counter()
    ds, truth = make_synthetic(a.kind, a.n, seed=a.seed)
    t_build = time.perf_counter() - t0
    phases["after_construction"] = mem()

    saved = init_path(a.kind, a.n, a.seed)
    if not saved.exists():
        raise SystemExit(f"no saved chordal start {saved}; run init_one.py first")
    initial = load_init(saved)
    phases["after_initialization"] = mem()
    n_factors = ds.graph.size()
    init_error = ds.graph.error(initial)

    params = make_params(a)
    t_start = [0.0]
    params.iterationHook = lambda it, e0, e1: os.write(
        1, f"[ITER] {int(it)} {float(e0)!r} {float(e1)!r} {time.perf_counter() - t_start[0]!r}\n"
        .encode())
    log_path = OUT / "logs" / f"{run_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    sys.stdout.flush()
    saved_fd = os.dup(1)
    log_f = open(log_path, "wb", buffering=0)
    os.dup2(log_f.fileno(), 1)                     # C++ PCG output + iteration markers
    failure, result, iterations = "", None, 0
    try:
        opt_cls = (gtsam.LevenbergMarquardtOptimizer if a.nonlinear == "LM"
                   else gtsam.GaussNewtonOptimizer)
        t0 = time.perf_counter()
        t_start[0] = t0
        opt = opt_cls(ds.graph, initial, params)
        result = opt.optimize()
        t_opt = time.perf_counter() - t0
        iterations = opt.iterations()
    except RuntimeError as e:
        t_opt = time.perf_counter() - t0
        failure = f"numerical failure: {str(e).splitlines()[0][:120]}"
    finally:
        sys.stdout.flush()
        os.dup2(saved_fd, 1)
        log_f.close()
    phases["after_optimization"] = mem()

    raw, inner, trailing = parse_log(log_path.read_text(errors="replace"))
    hist = [(it, e0, e1, t) for it, e0, e1, t in raw]
    final_error = ds.graph.error(result) if result is not None else float("nan")
    if result is not None and not math.isfinite(final_error):
        failure = "numerical failure: non-finite objective"
    reason = failure or termination([(it, e0, e1, t) for it, e0, e1, t in hist], params,
                                    init_error, iterations)
    if a.nonlinear == "LM" and not failure and reason == "stopped (other)":
        reason = "stopped: LM could not decrease the objective (lambda limit)"
    inner_flat = [k for solves in inner for k in solves] + trailing
    history = [{"iteration": 0, "time_s": 0.0, "objective": init_error, "inner_pcg": []}] + \
        [{"iteration": it, "time_s": t, "objective": e1, "inner_pcg": solves}
         for (it, _, e1, t), solves in zip(hist, inner)]
    hfile = OUT / "histories" / f"{run_id}.json"
    hfile.parent.mkdir(parents=True, exist_ok=True)
    hfile.write_text(json.dumps({"run_id": run_id, "kind": a.kind, "target_n": a.n,
                                 "n_poses": ds.n_poses, "n_factors": n_factors,
                                 "config": cfg, "history": history}))
    if result is not None:
        d = np.array([result.atPose3(k).translation() - truth.atPose3(k).translation()
                      for k in range(ds.n_poses)])
        pos_rmse = float(np.sqrt(np.mean(np.sum(d ** 2, axis=1))))
    else:
        pos_rmse = float("nan")

    row = {
        "run_id": run_id, "kind": a.kind, "target_n": a.n, "seed": a.seed, "repeat": a.repeat,
        "config": cfg, "nonlinear": a.nonlinear, "linear": a.linear,
        "linear_solver": params.getLinearSolverType(),
        "ordering": a.ordering if a.linear == "direct" else "",
        "preconditioner": a.precond if a.linear == "pcg" else "",
        "max_iter": a.max_iter, "rel_tol": a.rel_tol, "abs_tol": a.abs_tol,
        "pcg_max_iter": a.pcg_max_iter if a.linear == "pcg" else "",
        "pcg_eps_rel": a.pcg_eps_rel if a.linear == "pcg" else "",
        "pcg_eps_abs": a.pcg_eps_abs if a.linear == "pcg" else "",
        "n_poses": ds.n_poses, "n_edges": ds.n_edges, "n_loop_closures": ds.n_loop_closures,
        "n_factors": n_factors, **degree_stats(ds.n_poses, ds.edges),
        "t_construction_s": t_build, "t_opt_s": t_opt,
        "iterations": iterations, "t_per_iteration_s": t_opt / iterations if iterations else
        float("nan"),
        "linear_solves": len(inner_flat) if a.linear == "pcg" else iterations,
        "inner_pcg_total": sum(inner_flat) if a.linear == "pcg" else "",
        "inner_pcg_max": max(inner_flat) if a.linear == "pcg" and inner_flat else "",
        "inner_pcg_hit_max": sum(k >= a.pcg_max_iter for k in inner_flat)
        if a.linear == "pcg" else "",
        "init_objective": init_error, "final_objective": final_error,
        "init_objective_per_residual": init_error / n_factors,
        "final_objective_per_residual": final_error / n_factors,
        "expected_optimum_per_residual": 3 * (ds.n_edges - ds.n_poses + 1) / n_factors,
        "termination": reason, "pos_rmse_vs_truth": pos_rmse,
        "history_file": str(hfile.relative_to(REPO)), "log_file": str(log_path.relative_to(REPO)),
    }
    for phase, m in phases.items():
        row[f"rss_{phase}_mb"] = m["rss_mb"]
        row[f"peak_{phase}_mb"] = m["peak_mb"]
    row["peak_process_mb"] = phases["after_optimization"]["peak_mb"]
    print(json.dumps(row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
