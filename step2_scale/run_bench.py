"""
Step 2, approach 1 — benchmark the EXISTING pipeline (construction -> chordal init -> GTSAM
Gauss-Newton with default settings) over increasing sizes, before adding any other method.

Every instance (sphere, torus, cube x target sizes 500 ... 64000) runs in its own process under
the memory / time watchdog (step2_scale/watchdog.py). A killed run is recorded with its status
("out of memory", "timeout"); larger sizes of the same shape are then recorded as "skipped".

  step2_scale/old_results/bench_gn/bench.csv          one row per instance
  step2_scale/old_results/bench_gn/histories/*.json   objective vs time, every iteration

Usage:
  python step2_scale/run_bench.py
  python step2_scale/run_bench.py --kinds torus --sizes 500 1000
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "shared"))
sys.path.insert(0, str(REPO / "step2_scale"))
from synthetic import TARGET_SIZES  # noqa: E402
from watchdog import run_watched  # noqa: E402

WORKER = REPO / "step2_scale" / "bench_one.py"
OUT = REPO / "step2_scale" / "old_results" / "bench_gn"
PHASES = ["start", "after_construction", "after_initialization", "after_optimization"]
FIELDS = (["kind", "target_n", "seed", "status", "termination", "n_poses", "n_edges",
           "n_loop_closures", "n_factors", "deg_min", "deg_mean", "deg_median", "deg_max",
           "deg_std", "optimizer", "linear_solver", "ordering", "max_iterations",
           "t_construction_s", "t_init_s", "t_opt_s", "t_total_s", "t_process_s", "wall_s",
           "iterations", "t_per_iteration_s", "init_objective", "final_objective",
           "init_objective_per_residual", "final_objective_per_residual",
           "expected_optimum_per_residual", "pos_rmse_vs_truth", "peak_process_mb",
           "watchdog_max_rss_mb"]
          + [f"{k}_{p}_mb" for p in PHASES for k in ("rss", "peak")]
          + ["saved_init_max_abs_diff", "history_file"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kinds", nargs="+", default=["sphere", "torus", "cube"])
    ap.add_argument("--sizes", nargs="+", type=int, default=TARGET_SIZES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-iter", type=int, default=100)
    ap.add_argument("--mem-limit-gb", type=float, default=18.0)
    ap.add_argument("--timeout-min", type=float, default=60.0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "bench.csv"
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        for kind in args.kinds:
            failed = None
            for n in args.sizes:
                if failed:
                    row = dict(kind=kind, target_n=n, seed=args.seed,
                               status=f"skipped (smaller size: {failed})")
                else:
                    row, status = run_watched(WORKER, ["--kind", kind, "--n", str(n),
                                                       "--seed", str(args.seed),
                                                       "--max-iter", str(args.max_iter)],
                                              args.mem_limit_gb * 1024, args.timeout_min * 60)
                    row.setdefault("kind", kind); row.setdefault("target_n", n)
                    row.setdefault("seed", args.seed)
                    if status != "ok":
                        failed = status
                w.writerow(row)
                f.flush()
                if row["status"] == "ok":
                    print(f"{kind:6s} target {n:6d} n={row['n_poses']:6d} m={row['n_edges']:7d}  "
                          f"build {row['t_construction_s']:6.2f}s  init {row['t_init_s']:7.2f}s  "
                          f"GN {row['t_opt_s']:7.2f}s ({row['iterations']} it)  "
                          f"peak {row['peak_process_mb']:7.0f} MB  "
                          f"obj/res {row['init_objective_per_residual']:.3f} -> "
                          f"{row['final_objective_per_residual']:.3f}  [{row['termination']}]",
                          flush=True)
                else:
                    print(f"{kind:6s} target {n:6d}  {row['status']}", flush=True)
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
