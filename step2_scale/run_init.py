"""
Step 2, approach 1 — chordal initialization for every instance (sphere, torus, cube x target
sizes 500 ... 64000), each in its own process under a memory / time watchdog.

  results/step2_scale/init/<kind>_n<target>_s<seed>_chordal.npz   initialized poses
  results/step2_scale/init/init.csv                                one row per instance

A run whose resident memory passes --mem-limit-gb (default 18 of this machine's 24 GB) or whose
time passes --timeout-min is killed and recorded with status "out of memory" / "timeout"; the
larger sizes of that shape are then recorded as "skipped" (they would need even more).

Usage:
  python step2_scale/run_init.py
  python step2_scale/run_init.py --kinds cube --sizes 500 1000
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import psutil

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "shared"))
from synthetic import TARGET_SIZES  # noqa: E402

WORKER = REPO / "step2_scale" / "init_one.py"
OUT = REPO / "results" / "step2_scale" / "init"
FIELDS = ["kind", "target_n", "seed", "status", "n_poses", "n_edges", "n_loop_closures",
          "n_factors", "t_init_s", "wall_s", "mem_graph_mb", "mem_peak_mb", "mem_init_extra_mb",
          "watchdog_max_rss_mb", "init_cost", "init_cost_per_residual",
          "odom_cost_per_residual", "truth_cost_per_residual", "init_pos_rmse",
          "init_rot_err_deg", "init_file"]


def run_watched(args: list[str], mem_limit_mb: float, timeout_s: float) -> tuple[dict, str]:
    t0 = time.perf_counter()
    proc = subprocess.Popen([sys.executable, str(WORKER), *args], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    ps, max_rss, status = psutil.Process(proc.pid), 0.0, "ok"
    while proc.poll() is None:
        try:
            max_rss = max(max_rss, ps.memory_info().rss / 2**20)
        except psutil.NoSuchProcess:
            break
        if max_rss > mem_limit_mb:
            status = f"out of memory (> {mem_limit_mb / 1024:.0f} GB)"
        elif time.perf_counter() - t0 > timeout_s:
            status = f"timeout (> {timeout_s / 60:.0f} min)"
        if status != "ok":
            proc.kill()
            proc.wait()
            break
        time.sleep(0.25)
    out, err = proc.communicate()
    wall = time.perf_counter() - t0
    if status == "ok" and proc.returncode != 0:
        status = f"error: {err.strip().splitlines()[-1] if err.strip() else proc.returncode}"
    row = json.loads(out.strip().splitlines()[-1]) if status == "ok" else {}
    row.update(status=status, wall_s=wall, watchdog_max_rss_mb=max_rss)
    return row, status


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kinds", nargs="+", default=["sphere", "torus", "cube"])
    ap.add_argument("--sizes", nargs="+", type=int, default=TARGET_SIZES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mem-limit-gb", type=float, default=18.0)
    ap.add_argument("--timeout-min", type=float, default=60.0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "init.csv"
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
                    row, status = run_watched(["--kind", kind, "--n", str(n),
                                               "--seed", str(args.seed)],
                                              args.mem_limit_gb * 1024, args.timeout_min * 60)
                    row.setdefault("kind", kind); row.setdefault("target_n", n)
                    row.setdefault("seed", args.seed)
                    if status != "ok":
                        failed = status
                w.writerow(row)
                f.flush()
                if row["status"] == "ok":
                    print(f"{kind:6s} target {n:6d}  n={row['n_poses']:6d} m={row['n_edges']:7d}  "
                          f"init {row['t_init_s']:8.2f}s  peak {row['mem_peak_mb']:7.0f} MB  "
                          f"cost/res {row['init_cost_per_residual']:8.3f} "
                          f"(truth {row['truth_cost_per_residual']:.3f})  "
                          f"rot err {row['init_rot_err_deg']:.2f}°", flush=True)
                else:
                    print(f"{kind:6s} target {n:6d}  {row['status']}", flush=True)
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
