"""
Step 2 — how does GTSAM + chordal initialization scale?

  Approach 1 (grow)  : synthetic sphere, torus, cube at target sizes 500 ... 64000 poses
                       (shared/synthetic.py TARGET_SIZES): same spacing, constraints per pose and
                       noise, bigger shape. Actual pose counts are recorded (n_poses).
  Approach 2 (thin)  : benchmark datasets sphere-a, torus, cube with 0/15/25/50/75 % of their
                       loop closures removed at random (3 random seeds each).

Pipeline for every run: gtsam.InitializePose3 (chordal) -> GTSAM Gauss-Newton.
Each run is a separate process (step2_scale/run_one.py) so time and peak memory are clean.

Outputs: results/step2_scale/approach1.csv, approach2.csv (rows appended as runs finish).

Usage:
  python step2_scale/run_scaling.py                 # both approaches
  python step2_scale/run_scaling.py --approach 1
  python step2_scale/run_scaling.py --approach 1 --kinds sphere --append   # add one family
  python step2_scale/run_scaling.py --approach 2 --seeds 0 1 2 --drops 0 0.15 0.25 0.5 0.75
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "shared"))
from synthetic import DEFAULT_SIZES  # noqa: E402

WORKER = REPO / "step2_scale" / "run_one.py"
OUT = REPO / "step2_scale" / "old_results"


def run(args: list[str]) -> dict:
    proc = subprocess.run([sys.executable, str(WORKER), *args], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"run_one.py {' '.join(args)} failed:\n{proc.stderr}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def append(path: Path, row: dict) -> None:
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--approach", choices=["1", "2", "both"], default="both")
    ap.add_argument("--opt", choices=["GN", "LM", "DL"], default="GN")
    ap.add_argument("--kinds", nargs="+", default=["sphere", "torus", "cube"])
    ap.add_argument("--append", action="store_true",
                    help="approach 1: keep existing rows of approach1.csv, replace only --kinds")
    ap.add_argument("--datasets", nargs="+", default=["sphere", "torus", "grid"])
    ap.add_argument("--drops", nargs="+", type=float, default=[0.0, 0.15, 0.25, 0.5, 0.75])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.approach in ("1", "both"):
        path = OUT / "approach1.csv"
        if args.append and path.exists():          # drop old rows of the kinds being rerun
            with path.open() as f:
                keep = [r for r in csv.DictReader(f) if r["kind"] not in args.kinds]
            path.unlink()
            for r in keep:
                append(path, r)
        else:
            path.unlink(missing_ok=True)
        for kind in args.kinds:
            for n in DEFAULT_SIZES[kind]:
                r = run(["--mode", "synthetic", "--kind", kind, "--n", str(n), "--opt", args.opt])
                append(path, r)
                print(f"[1] {kind:6s} target {n:6d} n={r['n_poses']:6d} m={r['n_edges']:6d}  "
                      f"init {r['t_init_s']:7.2f}s  opt {r['t_opt_s']:7.2f}s  "
                      f"it {r['iterations']}  mem {r['mem_peak_mb']:7.0f} MB  "
                      f"pos err {r['pos_rmse']:.3f}", flush=True)

    if args.approach in ("2", "both"):
        path = OUT / "approach2.csv"
        path.unlink(missing_ok=True)
        for ds in args.datasets:
            for drop in args.drops:
                for seed in (args.seeds if drop > 0 else [0]):   # 0 % is deterministic
                    r = run(["--mode", "drop", "--dataset", ds, "--drop", str(drop),
                             "--seed", str(seed), "--opt", args.opt])
                    append(path, r)
                    print(f"[2] {ds:6s} drop {100 * drop:3.0f}% seed {seed}  "
                          f"m={r['n_edges']:6d}  init {r['t_init_s']:6.2f}s  "
                          f"opt {r['t_opt_s']:6.2f}s  it {r['iterations']}  "
                          f"mem {r['mem_peak_mb']:6.0f} MB  pos err {r['pos_rmse']:.3f}",
                          flush=True)
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
