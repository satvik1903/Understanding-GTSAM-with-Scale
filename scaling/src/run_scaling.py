"""
Scaling experiment: how does GTSAM batch solve time grow with problem size?

For each dataset, take the first N poses (shared preprocessor convention 2) for a
geometric sweep of N, and measure:

  t_linearize   one linearization of the nonlinear graph at the starting guess
  t_ordering    computing the variable elimination ordering
  t_eliminate   one multifrontal elimination + back-substitution (= one Gauss-Newton step)
  nnz_R         nonzeros in the square-root information matrix R (fill-in)
  t_total       full Levenberg-Marquardt solve, plus iterations and time per iteration

Why the separate pieces: LM's total time = (#iterations) x (time per iteration), and the
iteration count depends on noise and the starting guess (that is the convergence
sub-project's question). Per-iteration / per-elimination time is the clean measure of
how the *linear algebra* scales with N.

Timings are the median of --repeats runs, after one untimed warm-up run.

Solver: GTSAM's default linear solver is multifrontal Cholesky. On datasets with badly
conditioned information matrices (e.g. intel: some edges have entries ~1e12) Cholesky
fails, and LM then *silently* returns the starting guess after 0 iterations. Such rows
are marked solver_ok=False. QR is slower but numerically robust; run both with
--solvers CHOLESKY QR.

Usage (from the repo root):
  python scaling/src/run_scaling.py                          # all datasets, defaults
  python scaling/src/run_scaling.py --datasets sphere intel --repeats 3
  python scaling/src/run_scaling.py --orderings COLAMD METIS NATURAL --datasets garage
  python scaling/src/run_scaling.py --solvers CHOLESKY QR --datasets intel
"""
from __future__ import annotations

import argparse
import csv
import itertools
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "shared"))
from preprocess import load_dataset, load_registry  # noqa: E402

import gtsam  # noqa: E402

ORDERING_FNS = {
    "COLAMD": gtsam.Ordering.ColamdGaussianFactorGraph,
    "METIS": gtsam.Ordering.MetisGaussianFactorGraph,
    "NATURAL": gtsam.Ordering.NaturalGaussianFactorGraph,
}

SOLVERS = {
    # name: (LM linear solver type, elimination function for the one-step timing)
    "CHOLESKY": ("MULTIFRONTAL_CHOLESKY", None),   # None = GTSAM default (prefer Cholesky)
    "QR": ("MULTIFRONTAL_QR", gtsam.EliminateQR),
}

FIELDS = [
    "subproject", "dataset", "dim", "n_poses", "n_edges", "n_loop_closures",
    "method", "solver", "ordering", "repeats", "solver_ok",
    "t_linearize_s", "t_ordering_s", "t_eliminate_s", "nnz_R",
    "t_total_s", "iterations", "t_per_iter_s", "converged",
    "initial_error", "final_error",
    "gtsam_version", "machine",
]


def median_time(fn, repeats: int) -> tuple[float, object]:
    """Run fn once untimed (warm-up), then `repeats` timed runs; return (median s, last result)."""
    out = fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times), out


def fill_in(gfg: gtsam.GaussianFactorGraph, ordering: gtsam.Ordering) -> int:
    """Nonzeros of R after sequential elimination with this ordering (same fill as multifrontal)."""
    bn = gfg.eliminateSequential(ordering)
    return int(sum(np.count_nonzero(bn.at(i).R()) + np.count_nonzero(bn.at(i).S())
                   for i in range(bn.size())))


def size_sweep(total: int, n_sizes: int, n_min: int) -> list[int]:
    sizes = np.unique(np.geomspace(n_min, total, n_sizes).round().astype(int))
    return [int(s) for s in sizes]


def run_one(name: str, n: int, ordering_name: str, solver: str, repeats: int,
            max_iter: int, do_fill: bool) -> dict:
    ds = load_dataset(name, n_poses=n)
    graph, initial = ds.graph, ds.initial

    # 1) linearization
    t_lin, gfg = median_time(lambda: graph.linearize(initial), repeats)

    # 2) ordering
    order_fn = ORDERING_FNS[ordering_name]
    t_ord, ordering = median_time(lambda: order_fn(gfg), repeats)

    # 3) one elimination + solve (one Gauss-Newton step)
    lm_solver, elim_fn = SOLVERS[solver]

    def eliminate():
        bt = (gfg.eliminateMultifrontal(ordering) if elim_fn is None
              else gfg.eliminateMultifrontal(ordering, elim_fn))
        return bt.optimize()

    try:
        t_elim, _ = median_time(eliminate, repeats)
        elim_ok = True
    except RuntimeError:            # IndeterminateLinearSystemException (ill-conditioned)
        t_elim, elim_ok = float("nan"), False

    nnz = fill_in(gfg, ordering) if (do_fill and elim_ok) else ""

    # 4) full Levenberg-Marquardt solve
    def solve():
        params = gtsam.LevenbergMarquardtParams()
        params.setOrderingType(ordering_name)
        params.setLinearSolverType(lm_solver)
        params.setMaxIterations(max_iter)
        opt = gtsam.LevenbergMarquardtOptimizer(graph, initial, params)
        result = opt.optimize()
        return opt.iterations(), result

    t_total, (iters, result) = median_time(solve, repeats)
    e0, e1 = graph.error(initial), graph.error(result)
    solver_ok = elim_ok and iters > 0 and e1 < e0

    return {
        "subproject": "scaling",
        "dataset": name,
        "dim": ds.dim,
        "n_poses": ds.n_poses,
        "n_edges": ds.n_edges,
        "n_loop_closures": ds.n_loop_closures,
        "method": "LM",
        "solver": solver,
        "ordering": ordering_name,
        "repeats": repeats,
        "solver_ok": solver_ok,
        "t_linearize_s": t_lin,
        "t_ordering_s": t_ord,
        "t_eliminate_s": t_elim,
        "nnz_R": nnz,
        "t_total_s": t_total,
        "iterations": iters,
        "t_per_iter_s": t_total / max(iters, 1),
        "converged": solver_ok and iters < max_iter,
        "initial_error": e0,
        "final_error": e1,
        "gtsam_version": getattr(gtsam, "__version__", "unknown"),
        "machine": f"{platform.node()} {platform.machine()} {platform.processor()}".strip(),
    }


def main() -> int:
    registry = {k: v for k, v in load_registry().items() if not k.startswith("_")}
    default_ds = ["sphere", "torus", "grid", "garage", "intel", "mitb", "m3500"]

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=default_ds, choices=sorted(registry))
    ap.add_argument("--orderings", nargs="+", default=["COLAMD"], choices=sorted(ORDERING_FNS))
    ap.add_argument("--solvers", nargs="+", default=["CHOLESKY"], choices=sorted(SOLVERS))
    ap.add_argument("--n-sizes", type=int, default=8, help="sizes per dataset (geometric)")
    ap.add_argument("--n-min", type=int, default=100, help="smallest N")
    ap.add_argument("--repeats", type=int, default=5, help="timed runs per point (median)")
    ap.add_argument("--max-iter", type=int, default=100, help="LM iteration cap")
    ap.add_argument("--no-fill", action="store_true", help="skip nnz(R) (saves time)")
    ap.add_argument("--out", type=Path, default=REPO / "scaling" / "results" / "scaling.csv")
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not args.out.exists()
    with args.out.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for name in args.datasets:
            total = load_dataset(name).n_poses
            for n in size_sweep(total, args.n_sizes, args.n_min):
                for solver, ordering_name in itertools.product(args.solvers, args.orderings):
                    row = run_one(name, n, ordering_name, solver, args.repeats,
                                  args.max_iter, do_fill=not args.no_fill)
                    writer.writerow(row)
                    f.flush()
                    flag = "" if row["solver_ok"] else "  <-- SOLVER FAILED"
                    print(f"{name:7s} N={n:5d} E={row['n_edges']:6d} {solver:8s} {ordering_name:7s} "
                          f"elim={row['t_eliminate_s']*1e3:8.2f} ms  "
                          f"LM={row['t_total_s']:7.3f} s ({row['iterations']} it)  "
                          f"nnz(R)={row['nnz_R']}{flag}", flush=True)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
