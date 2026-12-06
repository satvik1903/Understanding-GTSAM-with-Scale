"""
Step 2 — solver comparison sweep: the same nonlinear optimizer with a sparse DIRECT linear solve
vs an iterative PCG linear solve, on identical objectives and identical (saved chordal) starts.

Every run is its own process under the memory / time watchdog (watchdog.py). Results are
appended to results/step2_scale/solvers/runs.csv; runs already there with status "ok" are
skipped, so the sweep can be resumed or extended (e.g. first small sizes, then larger).

Configurations (--configs): GN-direct (the existing pipeline), LM-direct, GN-pcg, LM-pcg
(PCG with block-Jacobi preconditioner); also accepted: GN-pcg-dummy, LM-pcg-dummy (no
preconditioner), GN-direct-METIS, LM-direct-METIS.

Instances: shape x target size x seed. Extra seeds are generated only up to --seeds-max-n and
timings are repeated --repeats times only up to --repeats-max-n (above: seed 0, one repeat).
A missing chordal start for (shape, size, seed) is created first with init_one.py (also
watched; its row goes to results/step2_scale/init/init.csv).

If a configuration is killed (out of memory / timeout) on a shape, its larger sizes on that
shape are recorded as "skipped" without running.

Examples:
  python step2_scale/run_solvers.py --sizes 500 1000 2000                     # small sweep
  python step2_scale/run_solvers.py --sizes 4000 8000 16000 32000 64000 --seeds 0
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "shared"))
sys.path.insert(0, str(REPO / "step2_scale"))
from init_one import init_path  # noqa: E402
from run_init import FIELDS as INIT_FIELDS  # noqa: E402
from synthetic import TARGET_SIZES  # noqa: E402
from watchdog import run_watched  # noqa: E402

SOLVE = REPO / "step2_scale" / "solve_one.py"
INIT = REPO / "step2_scale" / "init_one.py"
OUT = REPO / "results" / "step2_scale" / "solvers"
DEFAULT_CONFIGS = ["GN-direct", "GN-pcg", "LM-direct", "LM-pcg"]
FIELDS = ["run_id", "kind", "target_n", "seed", "repeat", "config", "status", "termination",
          "nonlinear", "linear", "linear_solver", "ordering", "preconditioner", "max_iter",
          "rel_tol", "abs_tol", "pcg_max_iter", "pcg_eps_rel", "pcg_eps_abs",
          "n_poses", "n_edges", "n_loop_closures", "n_factors", "deg_min", "deg_mean",
          "deg_median", "deg_max", "deg_std", "t_construction_s", "t_opt_s", "wall_s",
          "iterations", "t_per_iteration_s", "linear_solves", "inner_pcg_total",
          "inner_pcg_max", "inner_pcg_hit_max", "init_objective", "final_objective",
          "init_objective_per_residual", "final_objective_per_residual",
          "expected_optimum_per_residual", "pos_rmse_vs_truth", "peak_process_mb",
          "watchdog_max_rss_mb"] + \
         [f"{k}_{p}_mb" for p in ["start", "after_construction", "after_initialization",
                                  "after_optimization"] for k in ("rss", "peak")] + \
         ["history_file", "log_file"]


def config_args(cfg: str) -> list[str]:
    parts = cfg.split("-")
    args = ["--nonlinear", parts[0], "--linear", parts[1]]
    if parts[1] == "pcg" and len(parts) > 2:
        args += ["--precond", parts[2]]
    if parts[1] == "direct" and len(parts) > 2:
        args += ["--ordering", parts[2]]
    return args


def done_runs(path: Path) -> set:
    if not path.exists():
        return set()
    with path.open() as f:
        return {r["run_id"] for r in csv.DictReader(f) if r["status"] == "ok"}


def ensure_init(kind, n, seed, a) -> str:
    """Create the saved chordal start if it is missing. Returns 'ok' or the failure status."""
    if init_path(kind, n, seed).exists():
        return "ok"
    row, status = run_watched(INIT, ["--kind", kind, "--n", str(n), "--seed", str(seed)],
                              a.mem_limit_gb * 1024, a.timeout_min * 60)
    row.setdefault("kind", kind); row.setdefault("target_n", n); row.setdefault("seed", seed)
    ipath = REPO / "results" / "step2_scale" / "init" / "init.csv"
    new = not ipath.exists()
    with ipath.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INIT_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"  [init] {kind} target {n} seed {seed}: {status}"
          + (f"  ({row['t_init_s']:.2f}s)" if status == "ok" else ""), flush=True)
    return status


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kinds", nargs="+", default=["sphere", "torus", "cube"])
    ap.add_argument("--sizes", nargs="+", type=int, default=TARGET_SIZES)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--seeds-max-n", type=int, default=4000,
                    help="seeds other than the first only for target sizes <= this")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--repeats-max-n", type=int, default=8000,
                    help="repeat timings only for target sizes <= this")
    ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS)
    ap.add_argument("--max-iter", type=int, default=100)
    ap.add_argument("--rel-tol", type=float, default=1e-5)
    ap.add_argument("--abs-tol", type=float, default=1e-5)
    ap.add_argument("--pcg-max-iter", type=int, default=500)
    ap.add_argument("--pcg-eps-rel", type=float, default=1e-3)
    ap.add_argument("--pcg-eps-abs", type=float, default=1e-3)
    ap.add_argument("--mem-limit-gb", type=float, default=18.0)
    ap.add_argument("--timeout-min", type=float, default=30.0, help="per run")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "runs.csv"
    done = done_runs(path)
    common = ["--max-iter", str(a.max_iter), "--rel-tol", str(a.rel_tol),
              "--abs-tol", str(a.abs_tol), "--pcg-max-iter", str(a.pcg_max_iter),
              "--pcg-eps-rel", str(a.pcg_eps_rel), "--pcg-eps-abs", str(a.pcg_eps_abs)]
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        for kind in a.kinds:
            killed = {}                                   # config -> status that killed it
            for n in sorted(a.sizes):
                seeds = a.seeds if n <= a.seeds_max_n else a.seeds[:1]
                repeats = a.repeats if n <= a.repeats_max_n else 1
                for seed in seeds:
                    init_status = ensure_init(kind, n, seed, a)
                    for cfg in a.configs:
                        for rep in range(repeats):
                            run_id = f"{kind}_n{n}_s{seed}_{cfg}_r{rep}"
                            if run_id in done:
                                continue
                            base = dict(run_id=run_id, kind=kind, target_n=n, seed=seed,
                                        repeat=rep, config=cfg)
                            if init_status != "ok":
                                row = {**base, "status": f"no chordal start ({init_status})"}
                            elif cfg in killed:
                                row = {**base, "status": f"skipped (smaller size: {killed[cfg]})"}
                            else:
                                row, status = run_watched(
                                    SOLVE, ["--kind", kind, "--n", str(n), "--seed", str(seed),
                                            "--repeat", str(rep), *config_args(cfg), *common],
                                    a.mem_limit_gb * 1024, a.timeout_min * 60)
                                row = {**base, **row}
                                if status.startswith(("out of memory", "timeout")):
                                    killed[cfg] = status
                            w.writerow(row)
                            f.flush()
                            if row["status"] == "ok":
                                inner = (f" inner {row['inner_pcg_total']:>5}"
                                         if row["linear"] == "pcg" else " " * 12)
                                print(f"{kind:6s} n={row['n_poses']:6d} s{seed} r{rep} "
                                      f"{cfg:10s} it {row['iterations']:3d}{inner}  "
                                      f"opt {row['t_opt_s']:8.3f}s  peak "
                                      f"{row['peak_process_mb']:7.0f} MB  obj/res "
                                      f"{row['final_objective_per_residual']:.5f}  "
                                      f"[{row['termination']}]", flush=True)
                            else:
                                print(f"{kind:6s} target {n} s{seed} r{rep} {cfg:10s} "
                                      f"{row['status']}", flush=True)
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
